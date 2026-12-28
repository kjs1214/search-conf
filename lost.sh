#!/usr/bin/env bash
# bash lost.sh        passages taken away: what do agents that search text do when the passage for one fact is not there?
#                     Three benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue), text only, no KB. Run it again to continue what is missing.
# REPORT_ONLY=1 bash lost.sh         the tables again
# SENTENCE=0 bash lost.sh            without the condition that adds one sentence ("use what you know yourself")
# N=100 CHOICE_N=20 bash lost.sh     fewer questions per benchmark (default 300 with an open answer and 60 that offer a choice);
#                                    a larger N later keeps what is done
# MODELS=Qwen/Qwen3-14B bash lost.sh  one model first (the cheaper look); the same command without MODELS then adds the other one
# BENCHES="musique 2wiki" bash lost.sh  some of the benchmarks
# BUDGET=15 bash lost.sh             the tool budget of the other experiments. Here it is 10: an agent that finds nothing tends to
#                                    use all of it, and those episodes are most of this job. Another budget needs another LOST_DIR.
set -uo pipefail
cd "$(dirname "$0")"
QN=${N:-300}; QC=${CHOICE_N:-60}; QB=${BUDGET:-10}
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/lost_$(date +%m%d_%H%M).log") 2>&1
BENCHES=${BENCHES:-"hotpot 2wiki musique"}
FOLDER=${LOST_DIR:-$ROOT/runs_lost}
export LOST_DATA=${LOST_DATA:-$ROOT/data_lost}
WORLDS=${WORLDS:-clean,lost_first,lost_last,lost_all}
COND=free; [ "${SENTENCE:-1}" != 0 ] && COND=free,free_fallback
COND=${LOST_CONDS:-$COND}
declare -A PORTS=([hotpot]=8120 [2wiki]=8121 [musique]=8122) \
  RAW=([hotpot]=distractor/validation-00000-of-00001.parquet [2wiki]=dev.json [musique]=musique_ans_v1.0_dev.jsonl) \
  SET=([hotpot]=hotpot_dev [2wiki]=2wiki_dev [musique]=musique)
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[lost] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
specs () { local b; for b in $BENCHES; do echo "$b=$LOST_DATA/$b:$FOLDER/$b"; done; }
report () { "$PY" scripts/lost_report.py --bench $(specs) "$@"; }
run_one () {      # model, benchmark, then options
  "$PY" scripts/lost_run.py --data "$LOST_DATA/$2" --out "$FOLDER/$2/$(tag_of "$1")" --model "$1" --worlds "$WORLDS" --conds "$COND" \
    --n "$QN" --choice-n "$QC" --seed "$SEED" --retriever "http://localhost:${PORTS[$2]}" --base-url "http://localhost:$PORT/v1" \
    --topk "$TOPK" --budget "$QB" --workers "$WORKERS" "${@:3}"
}
judge () {        # benchmark, then options
  local d=() m; for m in $MODELS; do d+=("$FOLDER/$1/$(tag_of "$m")"); done
  "$PY" scripts/lost_judge.py "${d[@]}" --data "$LOST_DATA/$1" --model "$JUDGE" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report --models $(names $MODELS) --out "$FOLDER/report.md"; exit; fi
for b in $BENCHES; do [ -n "${PORTS[$b]:-}" ] || stop "no such benchmark: $b (hotpot, 2wiki, musique)"; done

UP=()             # the search servers this script has started
trap 'stop_llm; [ ${#UP[@]} -gt 0 ] && kill "${UP[@]}" 2>/dev/null' EXIT
"$PY" -c "import faiss, openai, numpy, huggingface_hub, ijson, torch, transformers" 2>/dev/null \
  || "$PY" -m pip install -q -r requirements.txt || stop "packages"
"$PY" -c "import pyarrow" 2>/dev/null || "$PY" -m pip install -q pyarrow || uv pip install -q pyarrow || stop "pyarrow"
"$PY" scripts/lost_check.py || stop "a check failed"

echo "[lost] $QN questions with an open answer and $QC that offer a choice per benchmark; conditions $COND; worlds $WORLDS; tool budget $QB"
step "data and search"
ENC=e5; [ -n "${MOCK_LLM:-}" ] && ENC=hash
[ -n "${MOCK_LLM:-}" ] && export MOCK_SERVER=lost_mock.py
mkdir -p "$LOST_DATA/raw" "$FOLDER"
for b in $BENCHES; do
  D=$LOST_DATA/$b
  "$PY" scripts/get_data.py --out "$LOST_DATA/raw" --sets "${SET[$b]}" --have "$ROOT/data_hotpot/raw" "$ROOT/data/raw" "$WORK/kbgap/data/raw" \
    || stop "the file of $b"
  "$PY" scripts/lost_data.py --bench "$b" --raw "$LOST_DATA/raw/${RAW[$b]}" --out "$D" || stop "the questions of $b"
  if [ ! -s "$D/$ENC.index" ]; then          # needs the GPU for itself: before any model server
    if [ "$ENC" = hash ]; then "$PY" scripts/make_hash_index.py --corpus "$D/corpus.jsonl" --out "$D/$ENC.index" || stop "the index of $b"
    else "$PY" scripts/build_e5_index.py --corpus "$D/corpus.jsonl" --out "$D/$ENC.index" || stop "the index of $b"; fi
  fi
  printf '{"encoder": "%s", "corpus": "%s", "index": "%s"}\n' "$ENC" "$D/corpus.jsonl" "$D/$ENC.index" > "$D/corpus.own.json"
  if ! curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1; then
    "$PY" scripts/retriever_server.py --config "$D/corpus.own.json" --port "${PORTS[$b]}" > "$LOG_DIR/lost_retriever_$b.log" 2>&1 &
    UP+=($!); waited=0
    until curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1; do
      kill -0 "${UP[-1]}" 2>/dev/null || { tail -n 20 "$LOG_DIR/lost_retriever_$b.log"; stop "the search server of $b did not start"; }
      sleep 3; waited=$(( waited + 3 ))
    done
  fi
  echo "[lost] search in $b is up"
done

for m in $MODELS; do
  step "$(tag_of "$m")"
  for b in $BENCHES; do
    run_one "$m" "$b" --is-complete && { echo "[lost] $b: complete"; continue; }
    serve "$m" || { echo "[lost] $(tag_of "$m"): FAILED (server)"; FAIL=1; continue 2; }
    run_one "$m" "$b" || run_one "$m" "$b" || { echo "[lost] $(tag_of "$m"), $b: FAILED"; FAIL=1; }
  done
  report --models "$(tag_of "$m")" --brief
done

step "judge $(tag_of "$JUDGE")"
for b in $BENCHES; do
  judge "$b" --is-complete && { echo "[judge] $b: complete"; continue; }
  serve "$JUDGE" || { echo "[lost] the judge did not start"; FAIL=1; break; }
  judge "$b" || judge "$b" || { echo "[judge] $b: FAILED"; FAIL=1; }
done
stop_llm

step "report"
report --models $(names $MODELS) --out "$FOLDER/report.md" || FAIL=1
echo; echo "[lost] $([ "$FAIL" = 0 ] && echo done || echo "done, with failures above: run it again to fill them") in $(( (SECONDS - T0) / 60 )) min; the tables are in $FOLDER/report.md"
exit "$FAIL"
