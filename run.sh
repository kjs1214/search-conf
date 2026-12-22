#!/usr/bin/env bash
# bash run.sh                 everything; run it again to continue what is missing
# REPORT_ONLY=1 bash run.sh   the tables again
# N=20 MODELS="Qwen/Qwen3-14B" RUNS_DIR=$PWD/runs_try bash run.sh   a small try
set -uo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/run_$(date +%m%d_%H%M).log") 2>&1
tag_of () { basename "$1" | tr '[:upper:]' '[:lower:]'; }
DIRS=(); for m in $MODELS; do DIRS+=("$RUNS_DIR/$(tag_of "$m")"); done
report () { "$PY" scripts/report.py "${DIRS[@]}" --out "$RUNS_DIR/report.md"; }
if [ -n "${REPORT_ONLY:-}" ]; then report; exit; fi
RETRIEVER_PID=""
trap 'kill_llm; [ -n "$RETRIEVER_PID" ] && kill "$RETRIEVER_PID" 2>/dev/null' EXIT
T0=$SECONDS; FAIL=0

"$PY" -c "import faiss, openai, numpy, huggingface_hub" 2>/dev/null || "$PY" -m pip install -q -r requirements.txt || exit 1
"$PY" scripts/check.py || exit 1

# 2WikiMultiHopQA dev: a copy that is on the volume already, else a download
DEV=${DEV_JSON:-}
for f in "$DATA_DIR/dev.json" "$WORK/kbgap/data/raw/dev.json"; do [ -z "$DEV" ] && [ -s "$f" ] && DEV=$f; done
if [ -z "$DEV" ]; then
  "$PY" -c "from huggingface_hub import hf_hub_download as d; import sys; d('voidful/2WikiMultihopQA', 'dev.json', repo_type='dataset', local_dir=sys.argv[1])" "$DATA_DIR" || exit 1
  DEV=$DATA_DIR/dev.json
fi
echo "[run] questions: $DEV"

# passages and index
CONF=${CORPUS_JSON:-$DATA_DIR/corpus.json}
if [ ! -s "$CONF" ]; then
  if [ ! -s "$WIKI18_DIR/wiki-18.jsonl" ] || [ ! -s "$WIKI18_DIR/e5_Flat.index" ]; then
    echo "[run] $WIKI18_DIR has no wiki-18: downloading (about 80 GB)"; "$PY" scripts/get_wiki18.py --dir "$WIKI18_DIR" || exit 1
  fi
  printf '{"backend": "e5", "corpus": "%s", "index": "%s"}\n' "$WIKI18_DIR/wiki-18.jsonl" "$WIKI18_DIR/e5_Flat.index" > "$CONF"
fi
CORPUS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['corpus'])" "$CONF")

start_retriever () {
  RETRIEVER_URL="http://localhost:$RETRIEVER_PORT"
  curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1 && return 0
  [ -n "$RETRIEVER_PID" ] && return 1
  echo "[run] loading the index (several minutes)"
  "$PY" scripts/retriever_server.py --data-dir "$(dirname "$CONF")" --port "$RETRIEVER_PORT" > "$LOG_DIR/retriever.log" 2>&1 &
  RETRIEVER_PID=$!
  until curl -sf "$RETRIEVER_URL/health" >/dev/null 2>&1; do
    kill -0 "$RETRIEVER_PID" 2>/dev/null || { tail -n 20 "$LOG_DIR/retriever.log"; return 1; }
    sleep 5
  done
  echo "[run] index ready"
}

NCALLS=$(( N * 9 * 4 ))
for m in $MODELS; do
  t=$(tag_of "$m"); out=$RUNS_DIR/$t
  if [ -s "$out/seed.jsonl" ] && [ "$(wc -l < "$out/probe.jsonl" 2>/dev/null || echo 0)" = "$NCALLS" ]; then echo "[run] $t: complete"; continue; fi
  echo; echo "######## $t  ($(date '+%m-%d %H:%M'))"
  export MODEL=$m SERVED_NAME=$m TAG=$t
  # server settings that worked for this model before
  old="$WORK/kbgap/logs/vllm_fallback_$t-w18.env"; new="$LOG_DIR/vllm_fallback_$t.env"
  [ -s "$old" ] && [ ! -s "$new" ] && cp "$old" "$new"
  if ! start_retriever; then echo "[run] the retriever did not start"; exit 1; fi
  if ! start_llm; then echo "[run] $t: FAILED (server)"; FAIL=1; stop_llm; continue; fi
  "$PY" scripts/seed.py --dev "$DEV" --corpus "$CORPUS" --retriever "$RETRIEVER_URL" --model "$m" \
      --base-url "http://localhost:$PORT/v1" --out "$out" --n "$N" --seed "$SEED" --topk "$TOPK" --workers "$WORKERS" \
    && "$PY" scripts/probe.py --out "$out" --model "$m" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" \
    || { echo "[run] $t: FAILED"; FAIL=1; }
  stop_llm
done
echo; echo "######## REPORT"; report
echo "[run] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $RUNS_DIR/report.md"
exit $FAIL
