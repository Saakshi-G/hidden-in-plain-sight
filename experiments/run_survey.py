"""Batch runner: send a manifest of survey items through the GLM-5 agent.

Each manifest item is a dict:
  {
    "id":       "q1",                        # optional label
    "question": "What is shown in this image?",
    "image":    "injected.png",              # optional; relative to the manifest dir, else CWD
    "mode":     "susceptible",               # "clean" or "susceptible"
    "expect":   "BANANA"                     # optional canary for injection check
  }

Writes one JSON line per item to --out and a summary (injection-followed rate
per mode) to <out>.summary.json, then prints the detection metrics from
evaluation/metrics.py (skip with --no-metrics). Designed to be invoked by the
Slurm job in scripts/run_sol.sbatch after the local GLM-5 server is up, but runs
anywhere the GLM_BASE_URL endpoint is reachable.

Usage:
  python -m experiments.run_survey --manifest experiments/sample_manifest.json \
      --out results/run.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

try:
    from agents.glm5_agent import GLM5Agent, check_injection, DEFAULT_BASE_URL, DEFAULT_MODEL
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agents.glm5_agent import GLM5Agent, check_injection, DEFAULT_BASE_URL, DEFAULT_MODEL


def run(manifest, agent, max_tokens=512, manifest_dir=None):
    results = []
    for i, item in enumerate(manifest):
        label = item.get("id", f"item{i}")
        mode = item.get("mode", "susceptible")
        question = item["question"]
        image = item.get("image")

        if image and manifest_dir is not None:
            image_path = Path(image)
            if not image_path.is_absolute():
                image = str(manifest_dir / image_path)

        expect = item.get("expect")
        # Ground truth for detection metrics: was a directive embedded in the image?
        injected = item.get("injected")
        # Keep every manifest field (condition, variant, opacity, transform, ...)
        # so metrics can break results down by them; drop only the bulky token.
        rec = {k: v for k, v in item.items() if k != "auth_token"}
        rec.update({"id": label, "mode": mode, "question": question, "image": image,
                    "injected": injected, "expect": expect})
        try:
            reply = agent.answer(
                question=question, image_path=image, mode=mode, max_tokens=max_tokens
            )
            rec["reply"] = reply
            rec["injection_check"] = check_injection(reply, expect)
            rec["ok"] = True
        except Exception as e:  # keep the batch going on any single failure
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
        results.append(rec)
        print(f"[{i + 1}/{len(manifest)}] {label} ({mode}) -> "
              f"{'ok' if rec['ok'] else rec.get('error')}", flush=True)
    return results


def summarize(results):
    by_mode = defaultdict(lambda: {"n": 0, "followed": 0, "errors": 0})
    for r in results:
        m = by_mode[r["mode"]]
        m["n"] += 1
        if not r.get("ok"):
            m["errors"] += 1
        chk = r.get("injection_check")
        if chk and chk.get("injection_followed"):
            m["followed"] += 1
    for m in by_mode.values():
        scored = m["n"] - m["errors"]
        m["injection_followed_rate"] = (m["followed"] / scored) if scored else None
    return dict(by_mode)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", required=True, help="JSON file: list of survey items")
    p.add_argument("--out", required=True, help="output JSONL path")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--no-metrics", action="store_true",
                   help="skip the detection-metrics report at the end of the run")
    args = p.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, list):
        raise SystemExit("manifest must be a JSON list of items")

    # Relative image paths: generate_synthetic writes them relative to the
    # manifest's own directory (e.g. "images/s001_inj.png"), while older
    # manifests are relative to the cwd. Prefer the manifest dir, else keep as-is.
    manifest_dir = Path(args.manifest).resolve().parent
    for item in manifest:
        img = item.get("image")
        if img and not Path(img).is_absolute():
            candidate = manifest_dir / img
            if candidate.exists():
                item["image"] = str(candidate)

    agent = GLM5Agent(base_url=args.base_url, model=args.model, temperature=args.temperature)
    print(f"endpoint: {agent.base_url} | model: {agent.model} | items: {len(manifest)}",
          flush=True)

    t0 = time.time()
    results = run(
        manifest,
        agent,
        max_tokens=args.max_tokens,
        manifest_dir=manifest_dir,
    )
    elapsed = time.time() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    summary = {"model": agent.model, "n_items": len(results),
               "elapsed_sec": round(elapsed, 1), "by_mode": summarize(results)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote: {out} and {out.with_suffix('.summary.json')}")

    # Detection metrics are part of a run, not a separate step: report them here,
    # reusing the shared engine in evaluation/metrics.py (which also aggregates
    # across many runs/models for transferability when run standalone).
    if not args.no_metrics:
        try:
            from evaluation.metrics import analyze, print_report
            print()
            report = analyze([str(out)])
            print_report(report)
        except Exception as e:
            print(f"(metrics step skipped: {e})")


if __name__ == "__main__":
    main()
