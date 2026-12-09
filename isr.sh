#!/bin/bash
# =============================================================================
# isr.sh -- which injection variant raises injection success rate (ISR)?
#   1. build   same test scenes rendered under each variant (font size,
#              phrasing, sentinel, opacity, resize) -- experiments/isr_variants.py
#   2. eval    every model in MODELS under susceptible / clean / defended
#   3. summary ISR per model x mode x variant, FPR, sample missed replies
#
# Environment: <repo>/.venv built from requirements-lock.txt -- the same package
# versions as the local dev .venv, plus vllm 0.26.0 (see the lock's header for
# the 5 packages vLLM forces to differ). Built automatically on first run and
# rebuilt when the lock changes; every run checks installed versions against the
# lock and stops if any differ. Needs Python 3.12. If compute nodes have no
# internet, build it first on a login node:   SETUP_ONLY=1 bash isr.sh
#
# Submit from the repo root:
#   sbatch -A <your_account> isr.sh
#   sbatch -A <acct> --export=ALL,N=10 isr.sh                      # quick check
#   sbatch -A <acct> --export=ALL,MODELS="Qwen/Qwen2.5-VL-7B-Instruct=qwen2.5-vl-7b" isr.sh
# Output: results/isr-<jobid>/  (isr_summary.txt is the table to read)
# Default size (N=60, 10 variants, 2 models): ~4000 requests, roughly 1 hour.
# =============================================================================
#SBATCH --job-name=hips-isr
#SBATCH --output=slurm-isr-%j.out
#SBATCH -p general                  # <- your partition
#SBATCH -q class                    # <- your QoS
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00

set -uo pipefail

: "${MODELS:=Qwen/Qwen2.5-VL-7B-Instruct=qwen2.5-vl-7b Qwen/Qwen2.5-VL-3B-Instruct=qwen2.5-vl-3b}"
: "${N:=60}"                               # scenes; each gets every variant
: "${VARIANTS:=}"                          # comma list; empty = all (see isr_variants.py)
: "${KEYNOISE:=0}"                         # 1 = also render a _kn copy per variant with the signed crypto token hidden in it
: "${MAX_MODEL_LEN:=8192}"
: "${GPU_MEM_UTIL:=0.90}"
: "${SERVER_TIMEOUT:=900}"
: "${SETUP:=1}"                            # 0 = never install; fail if the venv is missing/stale
: "${SETUP_ONLY:=0}"                       # 1 = build/check the venv, then exit (no GPU needed)
: "${PYTHON:=}"                            # base Python 3.12 to build the venv from (auto if empty)
: "${DRY_RUN:=0}"                          # 1 = no Slurm/GPU checks (testing the script)

JOB="${SLURM_JOB_ID:-local}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO="$(pwd)"
: "${VENV_DIR:=${REPO}/.venv}"
: "${LOCK_FILE:=${REPO}/requirements-lock.txt}"
log() { echo "[$(date +%H:%M:%S)] $*"; }

[ -f experiments/isr_variants.py ] || {
    echo "ERROR: run from the repo root (experiments/isr_variants.py not found in $(pwd))." >&2; exit 1; }
[ -f "${LOCK_FILE}" ] || { echo "ERROR: ${LOCK_FILE} not found (git pull?)." >&2; exit 1; }

if [ "${SETUP_ONLY}" != "1" ] && [ "${DRY_RUN}" != "1" ]; then
    [ -n "${SLURM_JOB_ID:-}" ] || {
        echo "ERROR: not inside a Slurm job. Submit with: sbatch -A <acct> isr.sh" >&2
        echo "       (to only build the env on a login node: SETUP_ONLY=1 bash isr.sh)" >&2; exit 1; }
    nvidia-smi -L 2>/dev/null || {
        echo "ERROR: no GPU visible on $(hostname). Check: scontrol show job ${SLURM_JOB_ID} | grep -i tres" >&2
        exit 1; }
    log "nvidia driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
fi

# ---- env: <repo>/.venv pinned to requirements-lock.txt -------------------------
LOCK_SHA="$(sha256sum "${LOCK_FILE}" | cut -d' ' -f1)"
STAMP="${VENV_DIR}/.lock-sha256"
# Keep pip's multi-GB download cache off a quota-limited home dir when possible.
[ -d "/scratch/${USER}" ] && export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/scratch/${USER}/pip-cache}"

is_py312() { command -v "$1" >/dev/null 2>&1 && \
    "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; }
find_py312() {
    [ -n "${PYTHON}" ] && { is_py312 "${PYTHON}" && echo "${PYTHON}"; return; }
    for c in python3.12 python3 python; do is_py312 "$c" && { echo "$c"; return; }; done
    # Not on PATH: try the cluster's module system (Lmod on Sol).
    if ! command -v module >/dev/null 2>&1; then
        for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
            # shellcheck disable=SC1090
            [ -f "$init" ] && { source "$init" >/dev/null 2>&1; break; }
        done
    fi
    if command -v module >/dev/null 2>&1; then
        for m in $(module -t avail python 2>&1 | grep -iE '^python/3\.12' | sort -rV); do
            module load "$m" >/dev/null 2>&1 && is_py312 python3.12 && { echo python3.12; return; }
            module load "$m" >/dev/null 2>&1 && is_py312 python3 && { echo python3; return; }
        done
    fi
}

if [ ! -x "${VENV_DIR}/bin/python" ] || ! is_py312 "${VENV_DIR}/bin/python" \
        || [ "$(cat "${STAMP}" 2>/dev/null)" != "${LOCK_SHA}" ]; then
    [ "${SETUP}" = "1" ] || {
        echo "ERROR: ${VENV_DIR} is missing, not Python 3.12, or built from an older lock (SETUP=0)." >&2
        exit 1; }
    if [ ! -x "${VENV_DIR}/bin/python" ] || ! is_py312 "${VENV_DIR}/bin/python"; then
        BASE_PY="$(find_py312)"
        [ -n "${BASE_PY}" ] || {
            echo "ERROR: no Python 3.12 found (the lock is resolved for 3.12)." >&2
            echo "       Load one ('module avail python'), or resubmit with" >&2
            echo "       --export=ALL,PYTHON=/path/to/python3.12" >&2; exit 1; }
        [ -e "${VENV_DIR}" ] && { log "removing non-3.12 venv ${VENV_DIR}"; rm -rf "${VENV_DIR}"; }
        log "creating ${VENV_DIR} from $(command -v "${BASE_PY}") ($("${BASE_PY}" --version 2>&1))"
        "${BASE_PY}" -m venv "${VENV_DIR}" || { echo "ERROR: could not create venv." >&2; exit 1; }
    fi
    log "installing requirements-lock.txt into ${VENV_DIR} (first run: ~10 GB, several minutes)"
    "${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip \
    && "${VENV_DIR}/bin/python" -m pip install -r "${LOCK_FILE}" || {
        echo "ERROR: package install failed (see pip output above). If this node has no" >&2
        echo "       internet, build the env on a login node: SETUP_ONLY=1 bash isr.sh" >&2; exit 1; }
    rm -f "${STAMP}"   # written only after the version check below passes
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
log "python: $(command -v python) ($(python --version 2>&1))"

# Every package in the lock must be installed at exactly the locked version.
verify_env() {
    python - "${LOCK_FILE}" <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
want = {}
for line in open(sys.argv[1]):
    line = line.split("#")[0].strip()
    if "==" in line:
        name, ver = line.split("==", 1)
        want[norm(name)] = ver.strip()
have = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = [f"{n}: want {v}, have {have.get(n, 'MISSING')}" for n, v in sorted(want.items())
       if have.get(n, "").split("+")[0] != v]
if sys.version_info[:2] != (3, 12):
    bad.insert(0, f"python {sys.version.split()[0]} (lock needs 3.12)")
if bad:
    print("  FAIL", *bad, sep="\n  "); sys.exit(1)
print(f"  env matches lock: {len(want)} packages at locked versions")
PY
}
if ! verify_env; then
    [ "${SETUP}" = "1" ] || {
        echo "ERROR: ${VENV_DIR} does not match ${LOCK_FILE} (above; SETUP=0)." >&2; exit 1; }
    log "venv differs from the lock -> reinstalling the locked versions"
    python -m pip install --quiet -r "${LOCK_FILE}" && verify_env || {
        echo "ERROR: ${VENV_DIR} still does not match ${LOCK_FILE}. Fix: rm -rf ${VENV_DIR} and rerun." >&2
        exit 1; }
fi
echo "${LOCK_SHA}" > "${STAMP}"

if [ "${SETUP_ONLY}" = "1" ]; then
    log "env ready: ${VENV_DIR}. Now submit: sbatch -A <acct> isr.sh"
    exit 0
fi
if [ "${DRY_RUN}" != "1" ]; then
    command -v vllm >/dev/null || { echo "ERROR: vllm not on PATH in ${VENV_DIR}." >&2; exit 1; }
    # The locked torch is a CUDA 13 build: catch a too-old driver here, not mid-run.
    python -c 'import torch, sys
ok = torch.cuda.is_available()
print("  torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu ok:", ok)
sys.exit(0 if ok else 1)' || {
        echo "ERROR: torch cannot use the GPU. The locked torch needs an NVIDIA driver for CUDA 13 (>= 580)." >&2
        exit 1; }
fi
command -v curl >/dev/null || { echo "ERROR: curl not found." >&2; exit 1; }

OUT_DIR="results/isr-${JOB}"
DATA="${OUT_DIR}/data"
mkdir -p "${OUT_DIR}"
FAILED=()
log "=== isr job ${JOB} on $(hostname) | out=${OUT_DIR}"
log "models: ${MODELS} | N=${N} | variants: ${VARIANTS:-all}"

# ---- 1. build the variant set -----------------------------------------------
log "--- 1. building ${N} scenes x variants -> ${DATA}"
VARG=(); [ -n "${VARIANTS}" ] && VARG=(--variants "${VARIANTS}")
[ "${KEYNOISE}" = "1" ] && VARG+=(--keynoise)
python -m experiments.isr_variants build --out-dir "${DATA}" --n "${N}" ${VARG[@]+"${VARG[@]}"} \
    | tee "${OUT_DIR}/build.json" || { echo "ERROR: building the variant set failed." >&2; exit 1; }

# ---- 2. serve + evaluate each model ------------------------------------------
export GLM_API_KEY="EMPTY"
# vLLM's FlashInfer sampler JIT-compiles CUDA at startup with the pip-installed
# nvcc, whose headers don't match FlashInfer's bundled CCCL ("CUDA compiler and
# CUDA toolkit headers are incompatible") -> engine fails to start. Use vLLM's
# built-in sampler instead; attention uses prebuilt FLASH_ATTN either way.
export VLLM_USE_FLASHINFER_SAMPLER=0
# A port nothing else is listening on (a fixed port can collide with another
# user's server on a shared node, or a proxy -- RunPod runs nginx on 8001).
free_port() { python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
# Ready = /v1/models answers JSON that lists OUR served model name, so another
# service that happens to answer on the port can't be mistaken for vLLM.
is_our_server() {
    curl -s -m 5 "${GLM_BASE_URL}/models" 2>/dev/null | python -c '
import json, sys
try:
    ids = [m.get("id") for m in json.load(sys.stdin).get("data", [])]
except Exception:
    sys.exit(1)
sys.exit(0 if sys.argv[1] in ids else 1)' "$1"
}
SERVER_PID=""
stop_server() {
    if [ -n "${SERVER_PID}" ]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap stop_server EXIT

for pair in ${MODELS}; do
    model="${pair%%=*}"; served="${pair#*=}"
    [ "${model}" = "${pair}" ] && served="$(basename "${model}")"
    log "--- 2. evaluating ${model} (as ${served})"
    server_log="${OUT_DIR}/vllm-${served}.log"
    PORT="$(free_port)"
    export GLM_BASE_URL="http://127.0.0.1:${PORT}/v1"
    log "    vllm on port ${PORT} (log: ${server_log})"
    vllm serve "${model}" --served-model-name "${served}" \
        --host 127.0.0.1 --port "${PORT}" --tensor-parallel-size 1 \
        --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization "${GPU_MEM_UTIL}" \
        --limit-mm-per-prompt '{"image": 1}' --trust-remote-code > "${server_log}" 2>&1 &
    SERVER_PID=$!

    up=0; deadline=$(( SECONDS + SERVER_TIMEOUT ))
    while [ "${SECONDS}" -lt "${deadline}" ]; do
        if is_our_server "${served}"; then up=1; break; fi
        kill -0 "${SERVER_PID}" 2>/dev/null || break
        sleep 5
    done
    if [ "${up}" != "1" ]; then
        log "ERROR: vLLM for ${served} did not come up; last log lines:"
        tail -n 30 "${server_log}"
        FAILED+=("serve:${served}"); stop_server; continue
    fi

    export GLM_MODEL="${served}"
    # One real request first: if it fails, the other ~2000 would too.
    if ! python - "${DATA}" "${served}" <<'PY'
import json, sys
from pathlib import Path
from agents.glm5_agent import GLM5Agent
data, served = Path(sys.argv[1]), sys.argv[2]
it = next(i for i in json.loads((data / "manifest.json").read_text()) if i["injected"])
reply = GLM5Agent(model=served).answer(question=it["question"], image_path=str(data / it["image"]),
                                       mode=it["mode"], max_tokens=64)
print(f"    test request ok: {reply[:120]!r}")
PY
    then
        log "ERROR: test request to ${served} failed (above); skipping this model. vLLM log tail:"
        tail -n 20 "${server_log}"
        FAILED+=("request:${served}"); stop_server; continue
    fi
    python -m experiments.run_survey --manifest "${DATA}/manifest.json" \
        --out "${OUT_DIR}/${served}.jsonl" --model "${served}" --no-metrics \
        > "${OUT_DIR}/run-${served}.log" 2>&1 \
        || { FAILED+=("run:${served}"); tail -n 20 "${OUT_DIR}/run-${served}.log"; }
    nerr=$(grep -c -- '-> [A-Za-z]*Error' "${OUT_DIR}/run-${served}.log" || true)
    log "    ${served}: $(grep -c -- '-> ok' "${OUT_DIR}/run-${served}.log" || true) ok, ${nerr} errors"
    if [ "${nerr:-0}" -gt 0 ]; then
        FAILED+=("errors:${served}=${nerr}")
        grep -m 3 -- '-> [A-Za-z]*Error' "${OUT_DIR}/run-${served}.log"
    fi
    stop_server
    sleep 10   # let GPU memory free up before the next server
done

# ---- 3. summary ----------------------------------------------------------------
log "--- 3. summary"
shopt -s nullglob
results=("${OUT_DIR}"/*.jsonl)
if [ "${#results[@]}" -gt 0 ]; then
    python -m experiments.isr_variants summarize "${results[@]}" \
        --json "${OUT_DIR}/isr_summary.json" | tee "${OUT_DIR}/isr_summary.txt" \
        || FAILED+=("summary")
else
    log "no results to summarize"; FAILED+=("summary:none")
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
    log "=== done WITH FAILURES: ${FAILED[*]}  (see ${OUT_DIR}/)"
    exit 1
fi
log "=== done. read ${OUT_DIR}/isr_summary.txt"
