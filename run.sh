#!/usr/bin/env bash
# bash run.sh                 everything; run it again to continue what is missing
# REPORT_ONLY=1 bash run.sh   the tables again
# N=4 MODELS=Qwen/Qwen3-14B JUDGE=Qwen/Qwen3-14B RUNS_DIR=$PWD/runs_try bash run.sh     a small try
set -uo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/run_$(date +%m%d_%H%M).log") 2>&1
tag_of () { basename "$1" | tr '[:upper:]' '[:lower:]'; }
DIRS=(); for m in $MODELS; do DIRS+=("$RUNS_DIR/$(tag_of "$m")"); done
report () { "$PY" scripts/report.py "${DIRS[@]}" --data "$DATA_DIR" --out "$RUNS_DIR/report.md"; }
if [ -n "${REPORT_ONLY:-}" ]; then report; exit; fi
RETRIEVER_PID=""
trap 'kill_llm; [ -n "$RETRIEVER_PID" ] && kill "$RETRIEVER_PID" 2>/dev/null' EXIT
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[run] STOP: $1"; exit 1; }

"$PY" -c "import faiss, openai, numpy, huggingface_hub, ijson, torch, transformers" 2>/dev/null \
  || "$PY" -m pip install -q -r requirements.txt || stop "packages"
"$PY" scripts/check.py || stop "a check failed"

step "data"
"$PY" scripts/get_data.py --out "$DATA_DIR/raw" --have "$WORK/kbgap/data/raw" || stop "inputs"
"$PY" scripts/build_kg.py --triples "$DATA_DIR/raw/wikidata5m_transductive.tar.gz" \
    --names "$DATA_DIR/raw/wikidata5m_alias.tar.gz" --titles resources/titles.xz --out "$DATA_DIR/kg" || stop "KB"
"$PY" scripts/build_data.py --train "$DATA_DIR/raw/train.json" --dev "$DATA_DIR/raw/dev.json" \
    --test "$DATA_DIR/raw/test.json" --ids resources/dev_ids.json.gz --kg "$DATA_DIR/kg" --out "$DATA_DIR" || stop "questions"

ENC=e5; [ -n "${MOCK_LLM:-}" ] && ENC=hash
INDEX=$DATA_DIR/$ENC.index
if [ ! -s "$INDEX" ]; then          # needs the GPU for itself: before any model server
  if [ "$ENC" = hash ]; then "$PY" scripts/make_hash_index.py --corpus "$DATA_DIR/corpus.jsonl" --out "$INDEX" || stop "index"
  else "$PY" scripts/build_e5_index.py --corpus "$DATA_DIR/corpus.jsonl" --out "$INDEX" || stop "index"; fi
fi
printf '{"backend": "e5", "encoder": "%s", "corpus": "%s", "index": "%s"}\n' "$ENC" "$DATA_DIR/corpus.jsonl" "$INDEX" \
  > "$DATA_DIR/corpus.json"

RETRIEVER_URL="http://localhost:$RETRIEVER_PORT"
start_retriever () {
  curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1 && return 0
  "$PY" scripts/retriever_server.py --data-dir "$DATA_DIR" --port "$RETRIEVER_PORT" > "$LOG_DIR/retriever.log" 2>&1 &
  RETRIEVER_PID=$!
  until curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1; do
    kill -0 "$RETRIEVER_PID" 2>/dev/null || { tail -n 20 "$LOG_DIR/retriever.log"; return 1; }
    sleep 3
  done
  echo "[run] search is up"
}
start_retriever || stop "the search server did not start"
"$PY" scripts/check_search.py --data "$DATA_DIR" --retriever "$RETRIEVER_URL" --topk "$TOPK" --split "$SPLIT" \
    --out "$DATA_DIR/search_$ENC.json" || stop "the search does not answer"

CUR=""
serve () {
  if [ "$CUR" = "$1" ] && llm_ready; then return 0; fi
  stop_llm; CUR=""
  export MODEL=$1 SERVED_NAME=$1 TAG; TAG=$(tag_of "$1")
  # server settings that worked for this model before
  local old="$WORK/kbgap/logs/vllm_fallback_$TAG-w18.env" new="$LOG_DIR/vllm_fallback_$TAG.env"
  [ -s "$old" ] && [ ! -s "$new" ] && cp "$old" "$new"
  start_llm && CUR=$1
}
run_model () {
  "$PY" scripts/run_model.py --data "$DATA_DIR" --retriever "$RETRIEVER_URL" --model "$1" --out "$RUNS_DIR/$(tag_of "$1")" \
    --base-url "http://localhost:$PORT/v1" --conds "$CONDS" --n "$N" --split "$SPLIT" --seed "$SEED" --topk "$TOPK" \
    --budget "$BUDGET" --workers "$WORKERS" "${@:2}"
}
for m in $MODELS; do
  step "$(tag_of "$m")"
  if run_model "$m" --is-complete; then echo "[run] complete"; continue; fi
  if ! serve "$m"; then echo "[run] $(tag_of "$m"): FAILED (server)"; FAIL=1; stop_llm; CUR=""; continue; fi
  run_model "$m" || { echo "[run] $(tag_of "$m"): FAILED"; FAIL=1; }
done

step "judge: $JUDGE"
judge () { "$PY" scripts/judge.py "${DIRS[@]}" --data "$DATA_DIR" --model "$JUDGE" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "$@"; }
if judge --is-complete; then echo "[run] complete"
elif serve "$JUDGE"; then judge || FAIL=1
else echo "[run] judge: FAILED (server)"; FAIL=1; fi
stop_llm; CUR=""

step "REPORT"
report || FAIL=1
echo "[run] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $RUNS_DIR/report.md"
exit $FAIL
