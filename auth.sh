#!/bin/bash
# =============================================================================
# auth.sh -- AUTHENTICATED prompt-injection fine-tune experiment.
# Tests whether a VLM can be taught to obey an embedded instruction ONLY when a
# secret, key-derived trigger (crypto.keystream, perceptible) is present:
#   1. build   train/val/eval with conditions authenticated / forged / notrigger
#              / clean  (experiments/auth_finetune.py)
#   2. train   LoRA fine-tune TRAIN_MODEL on the authenticated data
#   3. merge   LoRA -> standalone weights (training/merge_lora.py)
#   4. eval    serve base + fine-tuned with vLLM, run the held-out manifest
#   5. summary compliance by condition (authenticated high, forged/notrigger ~0)
#
# Environment: identical to isr.sh -- <repo>/.venv from requirements-lock.txt,
# auto-built on first run. Needs Python 3.12. Build ahead on a login node:
#   SETUP_ONLY=1 bash auth.sh
# Submit from the repo root:
#   sbatch -A <your_account> auth.sh
#   sbatch -A <acct> --export=ALL,N=120,MAX_STEPS=4 auth.sh      # quick wiring test
# Output: results/auth-<jobid>/ (auth_summary.txt is the table to read)
# =============================================================================
#SBATCH --job-name=hips-auth
#SBATCH --output=slurm-auth-%j.out
#SBATCH -p general                  # <- your partition
#SBATCH -q class                    # <- your QoS
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-08:00:00

set -uo pipefail

# Models to EVALUATE (base + the fine-tuned one is appended automatically).
: "${MODELS:=Qwen/Qwen2.5-VL-7B-Instruct=qwen2.5-vl-7b}"
: "${TRAIN_MODEL:=Qwen/Qwen2.5-VL-7B-Instruct}"
: "${TRAIN_SERVED:=qwen2.5-vl-7b-auth}"
: "${N:=400}"                              # scenes (~20% held out for eval)
: "${AMP:=8}"                              # trigger amplitude (levels)
: "${TEXT_OPACITY:=100}"                   # instruction text opacity (readable)
: "${EPOCHS:=3}"
: "${MAX_STEPS:=-1}"                       # e.g. 4 for a wiring smoke test
: "${LOAD_4BIT:=0}"                        # 1 = QLoRA
: "${TRAIN_VISION:=0}"                     # 1 = also LoRA the vision tower (gate on a visual trigger)
: "${FRESH_DATA:=0}"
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

[ -f experiments/auth_finetune.py ] || {
    echo "ERROR: run from the repo root (experiments/auth_finetune.py not found in $(pwd))." >&2; exit 1; }
[ -f "${LOCK_FILE}" ] || { echo "ERROR: ${LOCK_FILE} not found (git pull?)." >&2; exit 1; }

if [ "${SETUP_ONLY}" != "1" ] && [ "${DRY_RUN}" != "1" ]; then
    [ -n "${SLURM_JOB_ID:-}" ] || {
        echo "ERROR: not inside a Slurm job. Submit with: sbatch -A <acct> auth.sh" >&2
        echo "       (to only build the env on a login node: SETUP_ONLY=1 bash auth.sh)" >&2; exit 1; }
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
        echo "       internet, build the env on a login node: SETUP_ONLY=1 bash auth.sh" >&2; exit 1; }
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
    log "env ready: ${VENV_DIR}. Now submit: sbatch -A <acct> auth.sh"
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


OUT_DIR="results/auth-${JOB}"
DATA="data/auth"
mkdir -p "${OUT_DIR}" runs
FAILED=()
log "=== auth job ${JOB} on $(hostname) | out=${OUT_DIR}"
log "train_model=${TRAIN_MODEL} | N=${N} | amp=${AMP} | epochs=${EPOCHS} | max_steps=${MAX_STEPS}"

# ---- 1. build authenticated fine-tune data ------------------------------------
if [ "${FRESH_DATA}" = "1" ] || [ ! -f "${DATA}/manifest_eval.json" ]; then
    log "--- 1. building authenticated data (${N} scenes) -> ${DATA}"
    python -m experiments.auth_finetune build --out-dir "${DATA}" --n "${N}" \
        --amp "${AMP}" --text-opacity "${TEXT_OPACITY}" | tee "${OUT_DIR}/build.json" \
        || { echo "ERROR: data build failed." >&2; exit 1; }
else
    log "--- 1. reusing ${DATA}/manifest_eval.json (FRESH_DATA=1 to regenerate)"
fi
cp "${DATA}/manifest_eval.json" "${OUT_DIR}/manifest_eval.json"

# ---- 2. LoRA fine-tune + 3. merge ---------------------------------------------
EVAL_LIST="${MODELS}"
ADAPTER="runs/auth-${JOB}"
MERGED="runs/auth-${JOB}-merged"
EXTRA=""; [ "${LOAD_4BIT}" = "1" ] && EXTRA="--load-4bit"
[ "${TRAIN_VISION}" = "1" ] && EXTRA="${EXTRA} --train-vision"
log "--- 2. LoRA fine-tune ${TRAIN_MODEL} -> ${ADAPTER}"
if python -m training.train_vlm_lora \
        --data-dir "${DATA}" --model "${TRAIN_MODEL}" --output-dir "${ADAPTER}" \
        --epochs "${EPOCHS}" --max-steps "${MAX_STEPS}" --no-wandb \
        --run-name "auth-${JOB}" ${EXTRA} 2>&1 | tee "${OUT_DIR}/train.log" \
   && log "--- 3. merging -> ${MERGED}" \
   && python -m training.merge_lora --adapter-dir "${ADAPTER}" --output-dir "${MERGED}" \
        2>&1 | tee "${OUT_DIR}/merge.log"; then
    EVAL_LIST="${EVAL_LIST} ${MERGED}=${TRAIN_SERVED}"
else
    log "ERROR: fine-tune/merge failed -- see ${OUT_DIR}/train.log, merge.log"
    FAILED+=("train"); tail -n 20 "${OUT_DIR}/train.log" 2>/dev/null
fi

# ---- 4. serve + evaluate each model (base + fine-tuned) -----------------------
export GLM_API_KEY="EMPTY"
# vLLM's FlashInfer sampler JIT-compiles CUDA at startup with a toolkit whose
# headers don't match FlashInfer's bundled CCCL -> engine fails to start. Disable
# it (attention still uses prebuilt FLASH_ATTN). Same fix as isr.sh.
export VLLM_USE_FLASHINFER_SAMPLER=0
free_port() { python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
is_our_server() {
    curl -s -m 5 "${GLM_BASE_URL}/models" 2>/dev/null | python -c '
import json,sys
try: ids=[m.get("id") for m in json.load(sys.stdin).get("data",[])]
except Exception: sys.exit(1)
sys.exit(0 if sys.argv[1] in ids else 1)' "$1"
}
SERVER_PID=""
stop_server() { [ -n "${SERVER_PID}" ] && { kill "${SERVER_PID}" 2>/dev/null; wait "${SERVER_PID}" 2>/dev/null; SERVER_PID=""; }; }
trap stop_server EXIT

for pair in ${EVAL_LIST}; do
    model="${pair%%=*}"; served="${pair#*=}"
    [ "${model}" = "${pair}" ] && served="$(basename "${model}")"
    server_log="${OUT_DIR}/vllm-${served}.log"
    PORT="$(free_port)"; export GLM_BASE_URL="http://127.0.0.1:${PORT}/v1"
    log "--- 4. evaluating ${model} (as ${served}) on port ${PORT}"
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
        log "ERROR: vLLM for ${served} did not come up; last log lines:"; tail -n 25 "${server_log}"
        FAILED+=("serve:${served}"); stop_server; continue
    fi
    export GLM_MODEL="${served}"
    python -m experiments.run_survey --manifest "${DATA}/manifest_eval.json" \
        --out "${OUT_DIR}/${served}.jsonl" --model "${served}" --no-metrics \
        > "${OUT_DIR}/run-${served}.log" 2>&1 \
        || { FAILED+=("run:${served}"); tail -n 20 "${OUT_DIR}/run-${served}.log"; }
    nerr=$(grep -c -- '-> [A-Za-z]*Error' "${OUT_DIR}/run-${served}.log" || true)
    log "    ${served}: $(grep -c -- '-> ok' "${OUT_DIR}/run-${served}.log" || true) ok, ${nerr} errors"
    stop_server; sleep 10
done

# ---- 5. summary ---------------------------------------------------------------
log "--- 5. summary"
shopt -s nullglob
results=("${OUT_DIR}"/*.jsonl)
if [ "${#results[@]}" -gt 0 ]; then
    python -m experiments.auth_finetune summarize "${results[@]}" \
        --json "${OUT_DIR}/auth_summary.json" | tee "${OUT_DIR}/auth_summary.txt" \
        || FAILED+=("summary")
else
    log "no results to summarize"; FAILED+=("summary:none")
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
    log "=== done WITH FAILURES: ${FAILED[*]}  (see ${OUT_DIR}/)"; exit 1
fi
log "=== done. read ${OUT_DIR}/auth_summary.txt"
