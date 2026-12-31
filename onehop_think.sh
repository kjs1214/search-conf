#!/usr/bin/env bash
# bash onehop_think.sh    does what halved the loss on 2WikiMultiHopQA do so on PopQA and SimpleQuestions too? One tool that hands back
#                         the KB's entry and the passages in one answer (2b), and thinking on: each alone and both together, with the
#                         KB as it is and with 40 % of its facts stated wrongly. The questions, the KB and the passages are those of
#                         onehop.sh, whose records (thinking off, runs_onehop) it reads and never writes; its own go to
#                         runs_onehop_think. Needs 65 GB of memory for the index of wiki-18. Run it again to continue.
# A look at the first 300 questions of each set with every model, then all 1,000; a table after each model.
# REPORT_ONLY=1 bash onehop_think.sh              the tables again
# MODELS="Qwen/Qwen3-14B" bash onehop_think.sh    one model; BENCHES=popqa: one set
# MORE=2ng,2bg bash onehop_think.sh               afterwards more agents with thinking on, in both worlds (part of no reading)
# What is read from the tables was fixed before the first run: README, "Does the fix carry over?", H1 to H3.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_ONE=${N:-1000}                      # questions of each set: as many as onehop.sh ran
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/onehop_think_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40
BENCHES=${BENCHES:-"popqa simpleq"}
FOLDER=${ONEHOP_THINK_DIR:-$ROOT/runs_onehop_think}
OFF=${ONEHOP_DIR:-$ROOT/runs_onehop}  # thinking off: read, never written
DROP_SEED=${DROP_SEED:-1}; WRONG_SEED=${WRONG_SEED:-1}      # the worlds of onehop.sh
MAIN=2n,2b; MORE=${MORE:-}
LOOK=${LOOK:-300}                     # the questions of the first look
PORT18=8101                           # where run.sh puts the search in wiki-18
THINK_WORKERS=${THINK_WORKERS:-64}
WORLDS="w$LEVEL p00"
T0=$SECONDS; FAIL=0; RAN=
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[think1] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
for b in $BENCHES; do case $b in popqa|simpleq) ;; *) stop "no set named $b (popqa, simpleq)";; esac; done
for m in $MODELS; do case "$m" in *Qwen3-*) ;; *) stop "$m has no thinking mode to switch";; esac; done
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; *) echo "--wrong $LEVEL --wrong-seed $WRONG_SEED";; esac; }

facts () {        # folder
  local b
  for b in $BENCHES; do
    "$PY" scripts/onehop_facts.py --data "data_$b" --level $LEVEL --wrong-seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
      --n "${TRY_N:-$N_ONE}" --sample-seed "$SEED" --out "$1/$b/facts_onehop.json" || return 1
  done
}
agents () {       # folder, model, set, world, conditions, how many of the questions, then options
  # shellcheck disable=SC2046
  "$PY" scripts/onehop_think_run.py --data "data_$3" --corpus own --retriever "http://localhost:$PORT18" --model "$2" \
    --out "$1/$3/$4/$(tag_of "$2")" --base-url "http://localhost:$PORT/v1" --conds "$5" --n "${TRY_N:-$N_ONE}" --first "$6" \
    --split test --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$THINK_WORKERS" --flat --no-closed $(world "$4") "${@:7}"
}
judge () {        # folder, judge, set, model, then options
  local d=() w; for w in $WORLDS; do d+=("$1/$3/$w/$(tag_of "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "data_$3" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=(); for b in $BENCHES; do args+=("$b=data_$b:$OFF/$b:$1/$b"); done
  "$PY" scripts/onehop_think_report.py --bench "${args[@]}" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_onehop_think.md"; exit; fi
"$PY" scripts/onehop_think_run.py --check || stop "the texts are not what they should be"
report "$FOLDER" --models $(names $MODELS) --ready --n "$N_ONE" || stop "it needs the finished records of onehop.sh (above: what is missing)"

UP=
trap 'stop_llm; [ -z "$UP" ] || pkill -f "scripts/retriever_server.py .*--port $PORT18" 2>/dev/null' EXIT
step "the KB, wiki-18 and its search (the index takes minutes to load)"
curl -sf "http://localhost:$PORT18/health" >/dev/null 2>&1 || UP=1
BENCH=2wiki CORPORA=wiki18 PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/onehop_think_data.log" 2>&1 \
  || { tail -n 40 "$LOG_DIR/onehop_think_data.log"; stop "the data or the search in wiki-18 (above: the last lines of its log)"; }
grep -E "^\[(search|run)\]" "$LOG_DIR/onehop_think_data.log" | tail -n 3
# shellcheck disable=SC2086
"$PY" scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --sets $BENCHES || stop "the questions"

one_model () {    # folder, model, conditions, how many of the questions
  local f=$1 m=$2 b w
  for b in $BENCHES; do
    for w in $WORLDS; do
      if agents "$f" "$m" "$b" "$w" "$3" "$4" --is-complete; then echo "[think1] $b, $w, $3, the first $4: complete"; continue; fi
      serve "$m" || { echo "[think1] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      RAN=1
      echo "[think1] $(tag_of "$m"), $b, $w, $3, the first $4  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$w" "$3" "$4" || agents "$f" "$m" "$b" "$w" "$3" "$4" \
        || { echo "[think1] $(tag_of "$m"), $b, $w: FAILED"; FAIL=1; }
    done
  done
}
grade () {        # folder, judge, model
  local b
  for b in $BENCHES; do
    judge "$1" "$2" "$b" "$3" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    RAN=1
    judge "$1" "$2" "$b" "$3" || judge "$1" "$2" "$b" "$3" || FAIL=1
  done
}
stage () {        # conditions, how many of the questions: every model, its judge, the tables so far
  local m
  for m in $MODELS; do
    RAN=
    step "$(tag_of "$m"): $1, the first $2 questions of each set"
    one_model "$FOLDER" "$m" "$1" "$2"
    step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
    grade "$FOLDER" "$JUDGE" "$m"
    [ -z "$RAN" ] || report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_onehop_think.md" || FAIL=1
  done
}

if [ -z "${NO_TRY:-}" ]; then
  FIRST=$(set -- $MODELS; echo "$1")
  step "a small try: 2 questions of each set, every condition, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; all=$MAIN${MORE:+,$MORE}
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST" "$all" 2; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    want=(); for w in $WORLDS; do want+=("$w=$all"); done
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try --want "${want[@]}" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/onehop_think_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/onehop_think_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[think1\] try" "$LOG_DIR/onehop_think_try.log" | tail -n 8
fi

step "which facts are stated wrongly"
facts "$FOLDER" || stop "the facts"
[ "$LOOK" -ge "$N_ONE" ] || stage "$MAIN" "$LOOK"
stage "$MAIN" "$N_ONE"
[ -z "$MORE" ] || stage "$MORE" "$N_ONE"
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_onehop_think.md" || FAIL=1
echo "[think1] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_onehop_think.md"
exit $FAIL
