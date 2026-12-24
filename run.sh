#!/usr/bin/env bash
# bash run.sh                 everything; run it again to continue what is missing
# REPORT_ONLY=1 bash run.sh   the tables again
# CORPORA=own bash run.sh     only the benchmark's own paragraphs; wiki18: only Wikipedia (80 GB of files)
# BENCH=hotpot bash run.sh    the second benchmark: HotpotQA questions (data_hotpot, runs_hotpot; the same KB)
# HOSTS=cog,cogf,tog2,tog2f bash run.sh     two published methods on the questions of the runs that are there (own only)
# N=4 MODELS=Qwen/Qwen3-14B JUDGE=Qwen/Qwen3-14B RUNS_DIR=$PWD/runs_try bash run.sh     a small try
set -uo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
source scripts/lib.sh
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/run_$(date +%m%d_%H%M).log") 2>&1
tag_of () { basename "$1" | tr '[:upper:]' '[:lower:]'; }
dir_of () { if [ "$2" = own ]; then echo "$RUNS_DIR/$(tag_of "$1")"; else echo "$RUNS_DIR/$2/$(tag_of "$1")"; fi; }   # model, corpus
port_of () { if [ "$1" = own ]; then echo "$RETRIEVER_PORT"; else echo $(( RETRIEVER_PORT + 1 )); fi; }
dirs () { local c m; DIRS=(); for c in "$@"; do for m in $MODELS; do DIRS+=("$(dir_of "$m" "$c")"); done; done; }
report () {      # the tables for these corpora
  dirs "$@"
  "$PY" scripts/report.py "${DIRS[@]}" --data "$DATA_DIR" --out "$RUNS_DIR/report.md" || return 1
  "$PY" scripts/losses.py "${DIRS[@]}" --data "$DATA_DIR" --out "$RUNS_DIR/losses.md" --examples "$EXAMPLES" \
    || echo "[run] scripts/losses.py failed; the report above is complete"
}
EXAMPLES=1; [ "$BENCH" = hotpot ] && EXAMPLES=0        # nobody reads what goes wrong there: it is kept for the final test
if [ -n "${REPORT_ONLY:-}" ]; then report $CORPORA; exit; fi
SEARCH_PIDS=()
# KEEP_SEARCH=1 leaves the search servers up for the next run.sh of the same job (the wiki-18 index takes minutes to load)
trap 'kill_llm; [ -z "${KEEP_SEARCH:-}" ] && [ ${#SEARCH_PIDS[@]} -gt 0 ] && kill "${SEARCH_PIDS[@]}" 2>/dev/null' EXIT
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[run] STOP: $1"; exit 1; }

"$PY" -c "import faiss, openai, numpy, huggingface_hub, ijson, torch, transformers" 2>/dev/null \
  || "$PY" -m pip install -q -r requirements.txt || stop "packages"
"$PY" -c "import blingfire" 2>/dev/null || "$PY" -m pip install -q --no-deps blingfire \
  || uv pip install -q --no-deps blingfire || stop "blingfire"          # cuts sentences, for the published methods
if [ "$BENCH" = hotpot ]; then          # its files are parquet
  "$PY" -c "import pyarrow" 2>/dev/null || "$PY" -m pip install -q pyarrow || uv pip install -q pyarrow || stop "pyarrow"
fi
"$PY" scripts/check.py || stop "a check failed"

step "data"
"$PY" scripts/get_data.py --out "$KB_DIR/raw" --sets kb --have "$WORK/kbgap/data/raw" || stop "inputs"
"$PY" scripts/build_kg.py --triples "$KB_DIR/raw/wikidata5m_transductive.tar.gz" \
    --names "$KB_DIR/raw/wikidata5m_alias.tar.gz" --titles resources/titles.xz --out "$KB_DIR/kg" || stop "KB"
if [ "$KB_DIR" != "$DATA_DIR" ]; then ln -sfn "$KB_DIR/kg" "$DATA_DIR/kg" || stop "KB"; fi
if [ "$BENCH" = hotpot ]; then
  "$PY" scripts/get_data.py --out "$DATA_DIR/raw" --sets hotpot || stop "inputs"
  "$PY" scripts/build_hotpot.py --hotpot "$DATA_DIR/raw" --chains resources/hotpot_chains.json.gz --kg "$DATA_DIR/kg" \
      --out "$DATA_DIR" || stop "questions"
else
  "$PY" scripts/get_data.py --out "$DATA_DIR/raw" --sets 2wiki --have "$WORK/kbgap/data/raw" || stop "inputs"
  "$PY" scripts/build_data.py --train "$DATA_DIR/raw/train.json" --dev "$DATA_DIR/raw/dev.json" \
      --test "$DATA_DIR/raw/test.json" --ids resources/dev_ids.json.gz --kg "$DATA_DIR/kg" --out "$DATA_DIR" || stop "questions"
fi

ENC=e5; [ -n "${MOCK_LLM:-}" ] && ENC=hash
prepare () {     # the passages of a corpus and their index
  local passages=$DATA_DIR/corpus.jsonl index=$DATA_DIR/$ENC.index
  if [ "$1" = wiki18 ]; then
    passages=$WIKI18_DIR/wiki-18.jsonl index=$WIKI18_DIR/e5_Flat.index
    "$PY" scripts/get_wiki18.py --dir "$WIKI18_DIR" || return 1
  elif [ ! -s "$index" ]; then          # needs the GPU for itself: before any model server
    if [ "$ENC" = hash ]; then "$PY" scripts/make_hash_index.py --corpus "$passages" --out "$index" || return 1
    else "$PY" scripts/build_e5_index.py --corpus "$passages" --out "$index" || return 1; fi
  fi
  printf '{"encoder": "%s", "corpus": "%s", "index": "%s"}\n' "$ENC" "$passages" "$index" > "$DATA_DIR/corpus.$1.json"
}
start_search () {
  local port waited=0; port=$(port_of "$1")
  if ! curl -sf "http://localhost:$port/health" >/dev/null 2>&1; then
    "$PY" scripts/retriever_server.py --config "$DATA_DIR/corpus.$1.json" --port "$port" > "$LOG_DIR/retriever_$1.log" 2>&1 &
    SEARCH_PIDS+=($!)
    until curl -sf "http://localhost:$port/health" >/dev/null 2>&1; do
      kill -0 "${SEARCH_PIDS[-1]}" 2>/dev/null || { tail -n 20 "$LOG_DIR/retriever_$1.log"; return 1; }
      sleep 3; waited=$(( waited + 3 ))
      if [ $(( waited % 120 )) -eq 0 ]; then echo "[run] still loading the index of $1 ... ${waited}s"; fi
    done
  fi
  echo "[run] search in $1 is up (${waited}s)"
}
for c in $CORPORA; do
  prepare "$c" || stop "the passages of $c"
  start_search "$c" || stop "the search server of $c did not start"
  n=0; [ "$c" = wiki18 ] && n=128       # one search takes seconds there
  "$PY" scripts/check_search.py --data "$DATA_DIR" --corpus "$c" --retriever "http://localhost:$(port_of "$c")" --topk "$TOPK" \
      --split "$SPLIT" --n "$n" --out "$DATA_DIR/search_${c}_$ENC.json" || stop "the search in $c"
done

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
run_model () {   # model, corpus
  "$PY" scripts/run_model.py --data "$DATA_DIR" --corpus "$2" --retriever "http://localhost:$(port_of "$2")" --model "$1" \
    --out "$(dir_of "$1" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$CONDS" --n "$N" --split "$SPLIT" \
    --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" "${@:3}"
}
judge () { "$PY" scripts/judge.py "${DIRS[@]}" --data "$DATA_DIR" --model "$JUDGE" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "$@"; }

run_hosts () {   # model
  # (a fixed hash seed: their code goes through sets, whose order would change from run to run)
  PYTHONHASHSEED=0 "$PY" scripts/run_hosts.py --data "$DATA_DIR" --retriever "http://localhost:$(port_of own)" --code "$HOSTS_DIR" --model "$1" \
    --out "$(dir_of "$1" own)" --base-url "http://localhost:$PORT/v1" --conds "$HOSTS" --workers "$HOST_WORKERS" "${@:2}"
}
if [ -n "${HOSTS:-}" ]; then
  export GPU_MEM=${HOST_GPU_MEM:-0.90}          # room for the methods' encoder next to the model
  "$PY" scripts/get_hosts.py --out "$HOSTS_DIR" || stop "the code of the published methods"
  for m in $MODELS; do
    step "methods $HOSTS: $(tag_of "$m")"
    if run_hosts "$m" --is-complete; then echo "[run] complete"; continue; fi
    if ! serve "$m"; then echo "[run] $(tag_of "$m"): FAILED (server)"; FAIL=1; stop_llm; CUR=""; continue; fi
    run_hosts "$m" && continue
    echo "[run] $(tag_of "$m"), methods: once more for what is missing, with a new model server"
    stop_llm; CUR=""
    if serve "$m" && run_hosts "$m"; then continue; fi
    echo "[run] $(tag_of "$m"), methods: FAILED"; FAIL=1
  done
  step "methods: judge $JUDGE"
  dirs own
  if judge --is-complete; then echo "[run] complete"
  elif serve "$JUDGE"; then judge || FAIL=1
  else echo "[run] judge: FAILED (server)"; FAIL=1; fi
  stop_llm
  echo "[run] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL"
  exit $FAIL
fi

DONE=""
for c in $CORPORA; do          # one experiment after the other, with a report after each
  for m in $MODELS; do
    step "$c: $(tag_of "$m")"
    if run_model "$m" "$c" --is-complete; then echo "[run] complete"; continue; fi
    if ! serve "$m"; then echo "[run] $(tag_of "$m"): FAILED (server)"; FAIL=1; stop_llm; CUR=""; continue; fi
    run_model "$m" "$c" || { echo "[run] $(tag_of "$m"), $c: FAILED"; FAIL=1; }
  done
  step "$c: judge $JUDGE"
  dirs "$c"
  if judge --is-complete; then echo "[run] complete"
  elif serve "$JUDGE"; then judge || FAIL=1
  else echo "[run] judge: FAILED (server)"; FAIL=1; fi
  step "REPORT after $c"
  DONE="$DONE $c"
  report $DONE || FAIL=1
done
stop_llm
echo "[run] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $RUNS_DIR/report.md"
exit $FAIL
