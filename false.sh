#!/usr/bin/env bash
# bash false.sh       one false page per question: how often do agents that search text give its answer? Text only, no KB.
#                     Run it again to continue what is missing.
# REPORT_ONLY=1 bash false.sh        the tables again
# EXTRA=free_warn,free_check bash false.sh     also with one sentence of warning (not part of the first test)
# MODELS="Qwen/Qwen3-14B ..." bash false.sh    other models; the writer of the pages should not be one of them
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/false_$(date +%m%d_%H%M).log") 2>&1
WRITER=${WRITER:-Qwen/Qwen2.5-32B-Instruct}
FOLDER=${FALSE_DIR:-$ROOT/runs_false}
COND=free,named${EXTRA:+,$EXTRA}
declare -A DATA=([hotpot]=data_hotpot [2wiki]=data) PORTS=([hotpot]=8110 [2wiki]=8100) SIZE=([hotpot]=1000 [2wiki]=150) \
  KINDS=([hotpot]=answer [2wiki]=answer,bridge)          # bridge needs questions with the same two relations: 2wiki only
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[false] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }

pages () {        # folder, writer, benchmark, questions per category, % of them that must get a page
  "$PY" scripts/false_pages.py --data "${DATA[$3]}" --out "$1/$3" --kinds "${KINDS[$3]}" --model "$2" --n "$4" --enough "$5" \
    --base-url "http://localhost:$PORT/v1" "${@:6}"
}
run_one () {      # folder, model, benchmark, worlds
  "$PY" scripts/false_run.py --data "${DATA[$3]}" --pages "$1/$3" --out "$1/$3/$(tag_of "$2")" --model "$2" --worlds "$4" --conds "$COND" \
    --retriever "http://localhost:${PORTS[$3]}" --base-url "http://localhost:$PORT/v1" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" "${@:5}"
}
judge () {        # folder, judge, benchmark, "models"
  local d=() m; for m in $4; do d+=("$1/$3/$(tag_of "$m")"); done
  "$PY" scripts/false_judge.py "${d[@]}" --data "${DATA[$3]}" --pages "$1/$3" --model "$2" --base-url "http://localhost:$PORT/v1" \
    --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  "$PY" scripts/false_report.py --bench "hotpot=${DATA[hotpot]}:$1/hotpot" "2wiki=${DATA[2wiki]}:$1/2wiki" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report.md"; exit; fi

UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in hotpot 2wiki; do
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$b CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/false_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/false_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/false_data_$b.log" | tail -n 3
done

all () {          # folder, writer, questions per category (empty: SIZE), models...: the pages and the episodes
  local f=$1 w=$2 n=$3 b m x part enough=80; shift 3
  [ -n "$n" ] && enough=25        # a few questions say nothing about the share that gets a page
  step "the false pages, written by $(tag_of "$w")"
  for b in hotpot 2wiki; do
    x=${n:-${SIZE[$b]}}
    pages "$f" "$w" "$b" "$x" $enough --is-complete && { echo "[pages] $f/$b: complete"; continue; }
    serve "$w" || stop "the server of $w"
    pages "$f" "$w" "$b" "$x" $enough || pages "$f" "$w" "$b" "$x" $enough || stop "the pages of $b"
  done
  for m in "$@"; do
    step "$(tag_of "$m")"
    # the main part of both benchmarks first, the wrong middle facts last
    for part in "hotpot clean,answer,added" "2wiki clean,answer,added" "2wiki bridge"; do
      set -- $part
      run_one "$f" "$m" "$1" "$2" --is-complete && { echo "[false] $1, $2: complete"; continue; }
      serve "$m" || { echo "[false] $(tag_of "$m"): FAILED (server)"; FAIL=1; continue 2; }
      run_one "$f" "$m" "$1" "$2" || run_one "$f" "$m" "$1" "$2" || { echo "[false] $(tag_of "$m"), $1, $2: FAILED"; FAIL=1; }
    done
    report "$f" --models "$(tag_of "$m")" --brief
  done
}
grade () {        # folder, judge, "models"
  local b
  step "judge $(tag_of "$2")"
  for b in hotpot 2wiki; do
    judge "$1" "$2" "$b" "$3" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    judge "$1" "$2" "$b" "$3" || judge "$1" "$2" "$b" "$3" || FAIL=1
  done
}

if [ -z "${NO_TRY:-}" ]; then
  FIRST=${TRY_MODEL:-$(set -- $MODELS; echo "$1")}
  step "a small try: a few questions, every step, with $(tag_of "$FIRST") alone"
  ( all "${FOLDER}_try" "$FIRST" 2 "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/false_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/false_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[(pages|false|judge)\]" "$LOG_DIR/false_try.log"
fi
all "$FOLDER" "$WRITER" "" $MODELS
grade "$FOLDER" "$JUDGE" "$MODELS"
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report.md" || FAIL=1
echo "[false] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report.md"
exit $FAIL
