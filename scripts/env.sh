# source scripts/env.sh : paths and defaults. Every value can be overridden from outside.
export WORK=${WORK:-$HOME}
if [ -f "$WORK/venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then source "$WORK/venv/bin/activate"; fi
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT
export PYTHONPATH=$ROOT:${PYTHONPATH:-}
PY=python; command -v python >/dev/null 2>&1 || PY=python3; export PY
# BENCH: 2wiki (2WikiMultiHopQA), or hotpot (HotpotQA questions whose two facts people wrote down)
export BENCH=${BENCH:-2wiki}
if [ "$BENCH" = hotpot ]; then
  export DATA_DIR=${DATA_DIR:-$ROOT/data_hotpot} RUNS_DIR=${RUNS_DIR:-$ROOT/runs_hotpot} KB_DIR=${KB_DIR:-$ROOT/data}
  export CORPORA=${CORPORA:-own} CONDS=${CONDS:-s0,2,2r,2f,2b,2bf} N=${N:-1000} RETRIEVER_PORT=${RETRIEVER_PORT:-8110}
fi
export DATA_DIR=${DATA_DIR:-$ROOT/data} RUNS_DIR=${RUNS_DIR:-$ROOT/runs} LOG_DIR=${LOG_DIR:-$ROOT/logs}
export KB_DIR=${KB_DIR:-$DATA_DIR}                          # where the KB is: the same one for every benchmark
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen2.5-32B-Instruct microsoft/phi-4 Qwen/Qwen3-32B"}
export CORPORA=${CORPORA:-"own wiki18"}                     # which passages are searched: one experiment with each
export WIKI18_DIR=${WIKI18_DIR:-$WORK/wiki18}               # wiki-18 passages and their E5 index (scripts/get_wiki18.py)
export JUDGE=${JUDGE:-Qwen/Qwen3-32B}                       # reads the answers that are not the reference by rule
export CONDS=${CONDS:-s0,2,2r,2f,2b} N=${N:-150} SPLIT=${SPLIT:-dev} SEED=${SEED:-1}
export TOPK=${TOPK:-3} BUDGET=${BUDGET:-15} WORKERS=${WORKERS:-32}
export PORT=${PORT:-8000} RETRIEVER_PORT=${RETRIEVER_PORT:-8100}      # wiki18 is searched on the port after it
export TP=${TP:-1} MAX_LEN=${MAX_LEN:-16384} GPU_MEM=${GPU_MEM:-0.92}
export HOSTS_DIR=${HOSTS_DIR:-$WORK/third_party/CoG} HOST_WORKERS=${HOST_WORKERS:-96}     # the two published methods
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
