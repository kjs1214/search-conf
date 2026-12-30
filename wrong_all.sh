#!/usr/bin/env bash
# bash wrong_all.sh   the KB with wrong facts on every question of the two development halves, of every type (wrong.sh has the
#                     chain questions only): how many answers are lost when 40 % of the KB's facts are stated wrongly, by the type
#                     of the question, and whether an agent with that KB is still better off than the passages-only agent with
#                     its search box. The agents 2n and 2b at 0 and 40 %, the passages-only agents s0n and s0b once. A folder of
#                     its own (runs_wrong_all) with its own level 0: it shares no run file with a job of wrong.sh, drop.sh or
#                     text.sh. Run it again to continue what is missing.
# REPORT_ONLY=1 bash wrong_all.sh              the tables again
# MODELS="Qwen/Qwen3-14B" bash wrong_all.sh    one model; BENCHES=2wiki_all bash wrong_all.sh: one benchmark
# LEVELS="40 20 60" bash wrong_all.sh          more shares; AGENTS=2n,2b,2bw bash wrong_all.sh: with the warned agent
# N_2WIKI_ALL=1000 N_HOTPOT_ALL=500 bash wrong_all.sh    fewer questions (a sample of each development half)
# What is read from the tables was fixed before the first run: README, "Every question, the KB with wrong facts", F1.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/wrongall_$(date +%m%d_%H%M).log") 2>&1
LEVELS=${LEVELS:-"40"}                # % of the facts that are stated wrongly (0, the KB as it is, is always there)
BENCHES=${BENCHES:-"2wiki_all hotpot_all"}
FOLDER=${ALL_DIR:-$ROOT/runs_wrong_all}
DROP_SEED=${DROP_SEED:-1}             # in the runs' settings only: nothing is deleted here
WRONG_SEED=${WRONG_SEED:-1}           # as in wrong.sh: the same facts are wrong
AGENTS=${AGENTS:-2n,2b}               # at every level
PLAIN=${PLAIN-s0n,s0b}                # without the KB: once, at level 0
declare -A DATA=([hotpot_all]=data_hotpot_all [2wiki_all]=data_all) BASE=([hotpot_all]=data_hotpot [2wiki_all]=data) \
  PORTS=([hotpot_all]=8110 [2wiki_all]=8100) SIZE=([hotpot_all]=${N_HOTPOT_ALL:-100000} [2wiki_all]=${N_2WIKI_ALL:-100000})
T0=$SECONDS; FAIL=0
for b in $BENCHES; do
  [ -n "${DATA[$b]+x}" ] || { echo "[all] STOP: no benchmark named $b (2wiki_all, hotpot_all)"; exit 1; }
done
for l in $LEVELS; do
  [ "$l" -gt 0 ] 2>/dev/null && [ "$l" -lt 100 ] || { echo "[all] STOP: a level is a number from 1 to 99, not $l (0 is always there)"; exit 1; }
done
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[all] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
size_of () { echo "${TRY_N:-${SIZE[$1]}}"; }
dir_of () {       # folder, benchmark, level, model
  if [ "$3" = 0 ]; then printf '%s/%s/p00/%s' "$1" "$2" "$(tag_of "$4")"; else printf '%s/%s/w%02d/%s' "$1" "$2" "$3" "$(tag_of "$4")"; fi
}

facts () {        # folder: which facts are stated wrongly, and for the chain questions what the KB says about their two facts
  local b
  for b in $BENCHES; do
    "$PY" scripts/wrong_facts.py --data "${DATA[$b]}" --levels "$(echo $LEVELS | tr ' ' ,)" --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
      --split "$SPLIT" --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts_wrong.json" || return 1
  done
}
agents () {       # folder, model, benchmark, level, then options
  local conds=$AGENTS more=(--no-closed --wrong "$4" --wrong-seed "$WRONG_SEED")
  if [ "$4" = 0 ]; then conds=${PLAIN:+$PLAIN,}$AGENTS; more=(--drop 0 --drop-seed "$DROP_SEED"); fi
  "$PY" scripts/run_model.py --data "${DATA[$3]}" --corpus own --retriever "http://localhost:${PORTS[$3]}" --model "$2" \
    --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$conds" --n "$(size_of "$3")" \
    --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" --flat "${more[@]}" "${@:5}"
}
judge () {        # folder, judge, benchmark, model, then options
  local d=() l; for l in 0 $LEVELS; do d+=("$(dir_of "$1" "$3" "$l" "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "${DATA[$3]}" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=(); for b in $BENCHES; do args+=("$b=${DATA[$b]}:$1/$b"); done
  "$PY" scripts/wrong_all_report.py --bench "${args[@]}" --conds "$AGENTS" --plain "$PLAIN" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_wrong_all.md"; exit; fi

UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in $BENCHES; do
  base=${b%_all}                      # the passages, the KB and the search server of the benchmark
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$base CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/wrongall_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/wrongall_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/wrongall_data_$b.log" | tail -n 3
  "$PY" scripts/build_all.py --bench "$base" --data "${BASE[$b]}" --out "${DATA[$b]}" || stop "the questions of $b"
done

one_model () {    # folder, model: every level and benchmark
  local f=$1 m=$2 b l
  for l in 0 $LEVELS; do
    for b in $BENCHES; do
      if agents "$f" "$m" "$b" "$l" --is-complete; then echo "[all] $b, $l % wrong: complete"; continue; fi
      serve "$m" || { echo "[all] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[all] $(tag_of "$m"), $b, $l % of the KB stated wrongly  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$l" || agents "$f" "$m" "$b" "$l" || { echo "[all] $(tag_of "$m"), $b, $l %, agents: FAILED"; FAIL=1; }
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
  step "a small try: 2 questions of each benchmark, the KB as it is and the highest level, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; LEVELS=$(echo $LEVELS | tr ' ' '\n' | sort -n | tail -n 1)
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/wrongall_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/wrongall_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[all\] try" "$LOG_DIR/wrongall_try.log"
fi

step "which facts are stated wrongly"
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
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_wrong_all.md" || FAIL=1
echo "[all] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_wrong_all.md"
exit $FAIL
