#!/usr/bin/env bash
# bash text.sh      how the answers change when the text, not the KB, is what fails: a share of the passages that state the
#                   questions' facts state them wrongly ("stated"), or a share of the corpus's titles is gone ("lost"). The KB
#                   is as it is. The agents with the KB (2n, 2b, and 2b with one sentence of warning, 2bw) next to the
#                   passages-only agents with the same search boxes (s0n, s0b), the questions of drop.sh and wrong.sh. A folder
#                   of its own (runs_text), with its own level 0: it shares no file with a job of drop.sh or wrong.sh.
#                   Run it again to continue what is missing.
# REPORT_ONLY=1 bash text.sh           the tables again
# LEVELS="40 20 60" bash text.sh       more shares (the first run has 40 alone); KINDS=stated bash text.sh: one kind
# MODELS="Qwen/Qwen3-14B" bash text.sh    one model; BENCHES=2wiki bash text.sh: one benchmark; N=300: fewer questions of 2wiki
# What is read from the tables was fixed before the first run: README, "Passages gone or stated wrongly", T1 to T3. Two of the
# readings hold this world against the one of wrong.sh (the KB wrong, the passages right): its folder is read, never written.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_2WIKI=${N:-1000}                    # as in drop.sh
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/text_$(date +%m%d_%H%M).log") 2>&1
LEVELS=${LEVELS:-"40"}                # % of the facts' passages stated wrongly, and of the titles gone
KINDS=${KINDS:-"stated lost"}
BENCHES=${BENCHES:-"2wiki hotpot"}
FOLDER=${TEXT_DIR:-$ROOT/runs_text}
KB_RUNS=${KB_RUNS:-$ROOT/runs_drop}   # the folder of wrong.sh, for the readings that need the other world
DROP_SEED=${DROP_SEED:-1}             # in the runs' settings only: nothing is deleted here
TEXT_SEED=${TEXT_SEED:-1}
AGENTS=${AGENTS:-2n,2b,2bw}           # with the KB, where passages state facts wrongly and at level 0
AGENTS_LOST=${AGENTS_LOST:-2n,2b}     # with the KB, where titles are gone (the warning is about wrong facts)
PLAIN=${PLAIN:-s0n,s0b}               # without the KB: at every level, since here the passages are what changes
declare -A DATA=([hotpot]=data_hotpot [2wiki]=data) PORTS=([hotpot]=8110 [2wiki]=8100) SIZE=([hotpot]=${N_HOTPOT:-100000} [2wiki]=$N_2WIKI)
T0=$SECONDS; FAIL=0
for b in $BENCHES; do
  [ -n "${DATA[$b]+x}" ] || { echo "[text] STOP: no benchmark named $b (2wiki, hotpot)"; exit 1; }
done
for k in $KINDS; do
  [ "$k" = stated ] || [ "$k" = lost ] || { echo "[text] STOP: a kind is stated or lost, not $k"; exit 1; }
done
for l in $LEVELS; do
  [ "$l" -gt 0 ] 2>/dev/null && [ "$l" -lt 100 ] || { echo "[text] STOP: a level is a number from 1 to 99, not $l (0 is always there)"; exit 1; }
done
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[text] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
size_of () { echo "${TRY_N:-${SIZE[$1]}}"; }
worlds () { local k l; echo "clean:0"; for k in $KINDS; do for l in $LEVELS; do echo "$k:$l"; done; done; }
of () { case " $KINDS " in *" $1 "*) echo $LEVELS | tr ' ' ,;; esac; }                # the levels of a kind, "" when it is not run
dir_of () {       # folder, benchmark, world, model
  local k=${3%%:*} l=${3##*:}
  case "$k" in clean) printf '%s/%s/p00/%s' "$1" "$2" "$(tag_of "$4")";; lost) printf '%s/%s/l%02d/%s' "$1" "$2" "$l" "$(tag_of "$4")";;
    *) printf '%s/%s/t%02d/%s' "$1" "$2" "$l" "$(tag_of "$4")";; esac
}

facts () {        # folder: what the passages say about each question's two facts at each level, and the wrong values
  local b
  for b in $BENCHES; do
    "$PY" scripts/text_facts.py --data "${DATA[$b]}" --lost "$(of lost)" --stated "$(of stated)" --seed "$TEXT_SEED" \
      --drop-seed "$DROP_SEED" --split "$SPLIT" --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts_text.json" || return 1
  done
}
agents () {       # folder, model, benchmark, world, then options
  local k=${4%%:*} l=${4##*:} conds=$PLAIN,$AGENTS more=(--no-closed)
  [ "$k" = lost ] && conds=$PLAIN,$AGENTS_LOST
  [ "$k" = clean ] && more=()
  "$PY" scripts/text_run.py --kind "$k" --share "$l" --text-seed "$TEXT_SEED" --plan "$1/$3/facts_text.json" \
    --data "${DATA[$3]}" --corpus own --retriever "http://localhost:${PORTS[$3]}" --model "$2" \
    --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$conds" --n "$(size_of "$3")" \
    --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" --flat --drop 0 \
    --drop-seed "$DROP_SEED" ${more[@]+"${more[@]}"} "${@:5}"
}
judge () {        # folder, judge, benchmark, model, then options
  local d=() w; for w in $(worlds); do d+=("$(dir_of "$1" "$3" "$w" "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "${DATA[$3]}" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=() kb=(); for b in $BENCHES; do args+=("$b=${DATA[$b]}:$1/$b"); kb+=("$b=$KB_RUNS/$b"); done
  "$PY" scripts/text_report.py --bench "${args[@]}" --kb "${kb[@]}" --conds "$AGENTS" --lost-conds "$AGENTS_LOST" \
    --plain "$PLAIN" "${@:2}"
}
plans () {        # folder: where the scripted agent of a CPU check finds the wrong values (a model does not read this)
  local b out=; for b in $BENCHES; do out=$out:$1/$b/facts_text.json; done; echo "${out#:}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_text.md"; exit; fi

UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in $BENCHES; do
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$b CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/text_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/text_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/text_data_$b.log" | tail -n 3
done

one_model () {    # folder, model: every world and benchmark
  local f=$1 m=$2 b w
  for w in $(worlds); do
    for b in $BENCHES; do
      if agents "$f" "$m" "$b" "$w" --is-complete; then echo "[text] $b, $w: complete"; continue; fi
      serve "$m" || { echo "[text] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[text] $(tag_of "$m"), $b, $w  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$w" || agents "$f" "$m" "$b" "$w" || { echo "[text] $(tag_of "$m"), $b, $w, agents: FAILED"; FAIL=1; }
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
  step "a small try: 2 questions of each benchmark, every world of the highest level, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; LEVELS=$(echo $LEVELS | tr ' ' '\n' | sort -n | tail -n 1)
    export TEXT_PLANS=$(plans "${FOLDER}_try")
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    KB_RUNS=/nowhere report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/text_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/text_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[text\] try" "$LOG_DIR/text_try.log"
fi

step "which passages are gone, and which state a fact wrongly"
facts "$FOLDER" || stop "the facts"
export TEXT_PLANS=$(plans "$FOLDER")
for m in $MODELS; do
  step "$(tag_of "$m")"
  one_model "$FOLDER" "$m"
  step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
  grade "$FOLDER" "$JUDGE" "$m"
  report "$FOLDER" --models $(names $MODELS) --brief || FAIL=1
done
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_text.md" || FAIL=1
echo "[text] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_text.md"
exit $FAIL
