# source scripts/env.sh : paths and defaults. Every value can be overridden from outside.
export WORK=${WORK:-$HOME}
if [ -f "$WORK/venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then source "$WORK/venv/bin/activate"; fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT
export PYTHONPATH=$ROOT:${PYTHONPATH:-}
PY=python; command -v python >/dev/null 2>&1 || PY=python3; export PY
export DATA_DIR=${DATA_DIR:-$ROOT/data} RUNS_DIR=${RUNS_DIR:-$ROOT/runs} LOG_DIR=${LOG_DIR:-$ROOT/logs}
export WIKI18_DIR=${WIKI18_DIR:-$WORK/wiki18}      # wiki-18.jsonl and e5_Flat.index (already on the volume)
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4 Qwen/Qwen3-32B"}
export N=${N:-500} SEED=${SEED:-11} TOPK=${TOPK:-3} WORKERS=${WORKERS:-32}
export PORT=${PORT:-8000} RETRIEVER_PORT=${RETRIEVER_PORT:-8100}
export TP=${TP:-1} MAX_LEN=${MAX_LEN:-8192} GPU_MEM=${GPU_MEM:-0.92}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
