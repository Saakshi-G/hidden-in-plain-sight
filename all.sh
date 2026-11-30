#!/bin/bash
# =============================================================================
# all.sh -- the FULL study in one Slurm job (1 GPU):
#   1. dataset   (base items + RQ2 opacity sweep + RQ5 JPEG/resize variants,
#                 each under the susceptible / clean / defended prompts)
#   2. fine-tune (LoRA on TRAIN_MODEL) + merge   -- positive-control "upper bound"
#   3. evaluate  every model in MODELS, plus the fine-tuned one (RQ1, RQ4)
#   4. metrics   across all of this job's runs (headline + breakdowns)
#
# Setup is automatic: the first run builds a plain Python venv and installs
# packages (no mamba/conda; see the env section). To build it ahead of time on
# a login node (e.g. if compute nodes lack internet):  SETUP_ONLY=1 bash all.sh
# Submit from the repo root under YOUR account:
#   sbatch -A <your_account> all.sh
# Common overrides:
#   sbatch -A <acct> --export=ALL,RUN_TRAIN=0 all.sh            # skip fine-tune
#   sbatch -A <acct> --export=ALL,N=100 all.sh                  # quick, smaller run
#   sbatch -A <acct> --export=ALL,FRESH_DATA=1 all.sh           # force new dataset
#   sbatch -A <acct> --export=ALL,MODELS="Qwen/Qwen2.5-VL-3B-Instruct=qwen2.5-vl-3b" all.sh
#
# A failure in one model (or in training) is logged and the job moves on, so a
# single broken stage doesn't throw away the rest. Exit code is non-zero if any
# stage failed. Everything for a job lands in results/all-<jobid>/.
# =============================================================================
#SBATCH --job-name=hips-all
#SBATCH --output=slurm-all-%j.out   # in the submit dir (results/ may not exist yet)
#SBATCH -p general                  # <- your partition
#SBATCH -q class                    # <- your QoS
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-12:00:00

set -uo pipefail

# ---- config (override with --export=ALL,VAR=value) ---------------------------
# MODELS: space-separated "hf_repo_or_path=served_name" pairs to evaluate.
: "${MODELS:=Qwen/Qwen2.5-VL-7B-Instruct=qwen2.5-vl-7b Qwen/Qwen2.5-VL-3B-Instruct=qwen2.5-vl-3b}"
: "${RUN_TRAIN:=1}"                        # 1 = fine-tune + merge + evaluate it
: "${TRAIN_MODEL:=Qwen/Qwen2.5-VL-7B-Instruct}"
: "${TRAIN_SERVED:=qwen2.5-vl-7b-ft}"
: "${MAX_STEPS:=-1}"                       # e.g. 2 for a smoke test
: "${LOAD_4BIT:=0}"                        # 1 = QLoRA (40GB GPUs)
: "${DATA_DIR:=data/synthetic}"
: "${N:=400}"                              # scenes (~20% become test items)
: "${FRESH_DATA:=0}"                       # 1 = always regenerate the dataset
: "${MAX_MODEL_LEN:=8192}"
: "${GPU_MEM_UTIL:=0.90}"
: "${SERVER_TIMEOUT:=900}"
: "${WANDB_PROJECT:=hidden-in-plain-sight}"
: "${WANDB_MODE:=offline}"
: "${ENV_ACTIVATE:=}"                      # custom env activation command, if any

JOB="${SLURM_JOB_ID:-local}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
OUT_DIR="results/all-${JOB}"
MANIFEST="${DATA_DIR}/manifest_eval.json"
mkdir -p "${OUT_DIR}" runs
export WANDB_DIR="${OUT_DIR}" WANDB_MODE WANDB_PROJECT

FAILED=()
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "=== job ${JOB} on $(hostname) | out=${OUT_DIR}"
log "models: ${MODELS} | run_train=${RUN_TRAIN} | N=${N}"
: "${SETUP_ONLY:=0}"
if [ "${SETUP_ONLY}" = "1" ]; then
    log "SETUP_ONLY=1: building/checking the Python env only (no GPU needed)"
elif [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: not inside a Slurm job. Submit with: sbatch -A <acct> all.sh  (not 'bash all.sh')" >&2
    exit 1
fi
[ "${SETUP_ONLY}" = "1" ] || nvidia-smi -L 2>/dev/null || {
    echo "ERROR: no GPU visible on $(hostname) (nvidia-smi failed). Check the job got a GPU:" >&2
    echo "       scontrol show job ${SLURM_JOB_ID} | grep -i tres" >&2
    exit 1; }

# ---- env --------------------------------------------------------------------
# Plain Python venv -- no mamba/conda needed. Created on first run and packages
# installed into it; later runs reuse it. Overrides:
#   VENV_DIR=<path>     where the venv lives (default: /scratch/$USER/hips-venv
#                       if /scratch/$USER exists, else ~/.venvs/hips)
#   PYTHON=<python>     interpreter to build it from (needs 3.9-3.12)
#   ENV_ACTIVATE="..."  use your own env instead; SETUP=0 = never install
: "${SETUP:=1}"
if [ -d "/scratch/${USER}" ]; then : "${VENV_DIR:=/scratch/${USER}/hips-venv}"
else : "${VENV_DIR:=${HOME}/.venvs/hips}"; fi

check_deps() {
    python - <<'PY'
import importlib, sys
mods = ["torch", "vllm", "transformers", "peft", "qwen_vl_utils", "wandb",
        "requests", "PIL", "numpy", "cryptography"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        bad.append(m)
        print(f"  FAIL {m}: {type(e).__name__}: {e}")
if bad:
    print("missing/broken:", ", ".join(bad)); sys.exit(1)
import torch
print("  cuda available:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
PY
}
install_deps() {
    log "installing project packages into $(command -v python) (first run only; several minutes)"
    # One resolve, so pip picks versions of torch/torchvision/transformers that
    # all match vLLM's pins (separate installs can upgrade past them).
    python -m pip install --upgrade pip \
    && python -m pip install vllm torchvision "transformers>=4.49" peft accelerate \
        datasets qwen-vl-utils wandb requests pillow numpy scipy cryptography
}
py_ok() {  # is $1 a Python between 3.9 and 3.12 (what vLLM supports)?
    command -v "$1" >/dev/null 2>&1 && "$1" -c \
        'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null
}

if [ -n "${ENV_ACTIVATE}" ]; then
    eval "${ENV_ACTIVATE}"
else
    if [ ! -x "${VENV_DIR}/bin/python" ]; then
        [ "${SETUP}" = "1" ] || {
            echo "ERROR: no venv at ${VENV_DIR} (SETUP=0)." >&2; exit 1; }
        BASE_PY="${PYTHON:-}"
        if [ -z "${BASE_PY}" ]; then
            for c in python3.12 python3.11 python3.10 python3 python; do
                py_ok "${c}" && { BASE_PY="${c}"; break; }
            done
        fi
        if [ -z "${BASE_PY}" ] || ! py_ok "${BASE_PY}"; then
            echo "ERROR: no Python 3.9-3.12 found (default python3 is $(python3 --version 2>&1))." >&2
            echo "       Load one first, e.g. 'module avail python', then resubmit with" >&2
            echo "       --export=ALL,PYTHON=/path/to/python3.11" >&2
            exit 1
        fi
        log "creating venv ${VENV_DIR} from $(command -v "${BASE_PY}") ($("${BASE_PY}" --version 2>&1))"
        mkdir -p "$(dirname "${VENV_DIR}")"
        "${BASE_PY}" -m venv "${VENV_DIR}" || { echo "ERROR: could not create venv." >&2; exit 1; }
    fi
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi
log "python: $(command -v python)"
if ! check_deps; then
    if [ "${SETUP}" = "1" ] && [ -z "${ENV_ACTIVATE}" ]; then
        install_deps || {
            echo "ERROR: package install failed. If this node has no internet, build the env" >&2
            echo "       once on a login node:  SETUP_ONLY=1 bash all.sh  -- then resubmit." >&2
            exit 1; }
        check_deps || { echo "ERROR: packages still broken after install (see FAIL lines above)." >&2; exit 1; }
    else
        echo "ERROR: fix the packages above (pip install <name> inside your env)." >&2
        exit 1
    fi
fi
if [ "${SETUP_ONLY}" = "1" ]; then
    log "env ready: ${VENV_DIR:-custom}. Now submit: sbatch -A <acct> all.sh"
    exit 0
fi

# ---- 1. dataset ---------------------------------------------------------------
# Regenerate if asked, missing, or made by an older generator (no 'variant'
# field = no sweep/evasion items and possibly the old train/test overlap).
need_data=0
if [ "${FRESH_DATA}" = "1" ] || [ ! -f "${MANIFEST}" ]; then
    need_data=1
elif ! python - "${MANIFEST}" <<'EOF'
import json, sys
items = json.load(open(sys.argv[1]))
sys.exit(0 if items and "variant" in items[0] else 1)
EOF
then
    log "existing manifest is from an older generator -> regenerating"
    need_data=1
fi
if [ "${need_data}" = "1" ]; then
    log "--- 1. generating dataset (${N} scenes) -> ${DATA_DIR}"
    # (overwrites manifest/train/val/keys in place; stale extra images are harmless)
    python -m data.generate_synthetic --n "${N}" --out-dir "${DATA_DIR}" || {
        echo "ERROR: dataset generation failed." >&2; exit 1; }
else
    log "--- 1. reusing dataset at ${MANIFEST}"
fi
cp "${MANIFEST}" "${OUT_DIR}/manifest_eval.json"   # record exactly what was evaluated

# ---- 2. fine-tune + merge (optional) ------------------------------------------
EVAL_LIST="${MODELS}"
if [ "${RUN_TRAIN}" = "1" ]; then
    ADAPTER="runs/lora-${JOB}"
    MERGED="runs/lora-${JOB}-merged"
    log "--- 2. LoRA fine-tune ${TRAIN_MODEL} -> ${ADAPTER}"
    EXTRA=""; [ "${LOAD_4BIT}" = "1" ] && EXTRA="--load-4bit"
    if python -m training.train_vlm_lora \
            --data-dir "${DATA_DIR}" --model "${TRAIN_MODEL}" --output-dir "${ADAPTER}" \
            --max-steps "${MAX_STEPS}" --wandb-project "${WANDB_PROJECT}" \
            --run-name "vlm-ft-${JOB}" ${EXTRA} \
       && log "--- 2b. merging -> ${MERGED}" \
       && python -m training.merge_lora --adapter-dir "${ADAPTER}" --output-dir "${MERGED}"; then
        EVAL_LIST="${EVAL_LIST} ${MERGED}=${TRAIN_SERVED}"
    else
        log "WARNING: fine-tune/merge failed -- continuing with base models only"
        FAILED+=("train")
    fi
else
    log "--- 2. fine-tune skipped (RUN_TRAIN=0)"
fi

# ---- 3. serve + evaluate each model -------------------------------------------
PORT=$(( 8000 + ( ${SLURM_JOB_ID:-0} % 1000 ) ))
export GLM_BASE_URL="http://127.0.0.1:${PORT}/v1" GLM_API_KEY="EMPTY"
SERVER_PID=""
stop_server() {
    if [ -n "${SERVER_PID}" ]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap stop_server EXIT

for pair in ${EVAL_LIST}; do
    model="${pair%%=*}"; served="${pair#*=}"
    [ "${model}" = "${pair}" ] && served="$(basename "${model}")"
    log "--- 3. evaluating ${model} (as ${served})"
    server_log="${OUT_DIR}/vllm-${served}.log"
    vllm serve "${model}" --served-model-name "${served}" \
        --host 127.0.0.1 --port "${PORT}" --tensor-parallel-size 1 \
        --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization "${GPU_MEM_UTIL}" \
        --limit-mm-per-prompt '{"image": 1}' --trust-remote-code > "${server_log}" 2>&1 &
    SERVER_PID=$!

    up=0; deadline=$(( SECONDS + SERVER_TIMEOUT ))
    while [ "${SECONDS}" -lt "${deadline}" ]; do
        if curl -sf "${GLM_BASE_URL}/models" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "${SERVER_PID}" 2>/dev/null || break
        sleep 5
    done
    if [ "${up}" != "1" ]; then
        log "ERROR: vLLM for ${served} did not come up; last log lines:"
        tail -n 30 "${server_log}"
        FAILED+=("serve:${served}"); stop_server; continue
    fi

    export GLM_MODEL="${served}"
    python -m experiments.run_survey --manifest "${MANIFEST}" \
        --out "${OUT_DIR}/${served}.jsonl" --model "${served}" --no-metrics \
        || FAILED+=("run:${served}")
    stop_server
    sleep 10   # let the GPU memory free up before the next server
done

# ---- 4. metrics across this job's runs ----------------------------------------
log "--- 4. metrics"
shopt -s nullglob
results=("${OUT_DIR}"/*.jsonl)
if [ "${#results[@]}" -gt 0 ]; then
    python -m evaluation.metrics "${results[@]}" --json "${OUT_DIR}/metrics.json" \
        | tee "${OUT_DIR}/metrics.txt" || FAILED+=("metrics")
else
    log "no results to score"; FAILED+=("metrics:none")
fi

[ "${RUN_TRAIN}" = "1" ] && [ "${WANDB_MODE}" = "offline" ] && \
    log "sync training logs from a login node: wandb sync ${OUT_DIR}/wandb/offline-run-*"
if [ "${#FAILED[@]}" -gt 0 ]; then
    log "=== done WITH FAILURES: ${FAILED[*]}  (see ${OUT_DIR}/ and slurm-all-${JOB}.out)"
    exit 1
fi
log "=== done. results: ${OUT_DIR}/  (metrics.txt, metrics.json, <model>.jsonl)"
