#!/usr/bin/env bash
# bash onehop.sh    do the findings of wrong.sh hold on other questions and other passages? PopQA and SimpleQuestions (people wrote
#                   its questions), one fact a question, the same KB as it is, with 40 % of its facts deleted and with 40 % stated
#                   wrongly, and all of Wikipedia (wiki-18 with E5, as in Search-R1) to search. A folder of its own (runs_onehop).
#                   Needs what run.sh with CORPORA=wiki18 needs: 65 GB of memory for the index. Run it again to continue.
# REPORT_ONLY=1 bash onehop.sh               the tables again
# MODELS="Qwen/Qwen3-14B" bash onehop.sh     one model; BENCHES=popqa: one set; N=300: fewer questions, N=20000: all of them
# What is read from the tables was fixed before the first run: README, "Questions about one fact", O1 to O3.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_ONE=${N:-1000}                      # questions of each set, the first of an order fixed by the seed
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/onehop_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40
BENCHES=${BENCHES:-"popqa simpleq"}
FOLDER=${ONEHOP_DIR:-$ROOT/runs_onehop}
DROP_SEED=${DROP_SEED:-1}             # the worlds of drop.sh and wrong.sh
WRONG_SEED=${WRONG_SEED:-1}
AS_IS=${AS_IS:-s0n,s0b,2n,2b}         # with the KB as it is; the first two do not use it
GONE=${GONE:-2n,2b}                   # with 40 % deleted
WRONG=${WRONG:-2n,2b,2bt,2bw,2be}     # with 40 % stated wrongly
PORT18=8101                           # where run.sh puts the search in wiki-18
ONE_WORKERS=${ONE_WORKERS:-64}        # a search costs the same for 1 question as for 64
T0=$SECONDS; FAIL=0
for b in $BENCHES; do case $b in popqa|simpleq) ;; *) echo "[onehop] STOP: no set named $b (popqa, simpleq)"; exit 1;; esac; done
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[onehop] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
conds_of () { case $1 in p00) echo "$AS_IS";; p*) echo "$GONE";; *) echo "$WRONG";; esac; }
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; p*) echo "--drop $LEVEL --drop-seed $DROP_SEED --no-closed";;
           *) echo "--wrong $LEVEL --wrong-seed $WRONG_SEED --no-closed";; esac; }
WORLDS="p00 w$LEVEL p$LEVEL"

facts () {        # folder
  local b
  for b in $BENCHES; do
    "$PY" scripts/onehop_facts.py --data "data_$b" --level $LEVEL --wrong-seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
      --n "${TRY_N:-$N_ONE}" --sample-seed "$SEED" --out "$1/$b/facts_onehop.json" || return 1
  done
}
agents () {       # folder, model, set, world, then options
  # shellcheck disable=SC2046
  "$PY" scripts/onehop_run.py --data "data_$3" --corpus own --retriever "http://localhost:$PORT18" --model "$2" \
    --out "$1/$3/$4/$(tag_of "$2")" --base-url "http://localhost:$PORT/v1" --conds "$(conds_of "$4")" --n "${TRY_N:-$N_ONE}" \
    --split test --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$ONE_WORKERS" --flat $(world "$4") "${@:5}"
}
judge () {        # folder, judge, set, model, then options
  local d=() w; for w in $WORLDS; do d+=("$1/$3/$w/$(tag_of "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "data_$3" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=(); for b in $BENCHES; do args+=("$b=data_$b:$1/$b"); done
  "$PY" scripts/onehop_report.py --bench "${args[@]}" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_onehop.md"; exit; fi

UP=
trap 'stop_llm; [ -z "$UP" ] || pkill -f "scripts/retriever_server.py .*--port $PORT18" 2>/dev/null' EXIT
step "the KB, wiki-18 and its search (the index takes minutes to load)"
curl -sf "http://localhost:$PORT18/health" >/dev/null 2>&1 || UP=1
BENCH=2wiki CORPORA=wiki18 PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/onehop_data.log" 2>&1 \
  || { tail -n 40 "$LOG_DIR/onehop_data.log"; stop "the data or the search in wiki-18 (above: the last lines of its log)"; }
grep -E "^\[(search|run)\]" "$LOG_DIR/onehop_data.log" | tail -n 3
# shellcheck disable=SC2086
"$PY" scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --sets $BENCHES || stop "the questions"

one_model () {    # folder, model
  local f=$1 m=$2 b w
  for b in $BENCHES; do
    for w in $WORLDS; do
      if agents "$f" "$m" "$b" "$w" --is-complete; then echo "[onehop] $b, $w: complete"; continue; fi
      serve "$m" || { echo "[onehop] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[onehop] $(tag_of "$m"), $b, $w  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$w" || agents "$f" "$m" "$b" "$w" || { echo "[onehop] $(tag_of "$m"), $b, $w: FAILED"; FAIL=1; }
    done
  done
}
grade () {        # folder, judge, model
  local b
  for b in $BENCHES; do
    judge "$1" "$2" "$b" "$3" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    judge "$1" "$2" "$b" "$3" || judge "$1" "$2" "$b" "$3" || FAIL=1
  done
}

if [ -z "${NO_TRY:-}" ]; then
  FIRST=${TRY_MODEL:-$(set -- $MODELS; echo "$1")}
  step "a small try: 2 questions of each set, every condition, with $(tag_of "$FIRST") alone"
  ( TRY_N=2
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    want=(); for w in $WORLDS; do want+=("$w=$(conds_of "$w")"); done
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try --want "${want[@]}" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/onehop_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/onehop_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[onehop\] try" "$LOG_DIR/onehop_try.log" | tail -n 4
fi

step "which facts are gone, which are stated wrongly"
facts "$FOLDER" || stop "the facts"
for m in $MODELS; do
  step "$(tag_of "$m")"
  one_model "$FOLDER" "$m"
  step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
  grade "$FOLDER" "$JUDGE" "$m"
  report "$FOLDER" --models $(names $MODELS) --brief || FAIL=1
done
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_onehop.md" || FAIL=1
echo "[onehop] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_onehop.md"
exit $FAIL
