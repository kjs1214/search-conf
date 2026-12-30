#!/usr/bin/env bash
# bash wrong.sh     how the answers change when 20, 40 and 60 % of the KB's facts are stated wrongly (the object of a fact is
#                   replaced by the object of another fact with the same relation): the agents 2n, 2 and 2b, and 2 and 2b with
#                   one sentence of warning (2w, 2bw). Once, because they do not use the KB: the passages-only agents s0n, s0
#                   and s0b. The same questions, models and folder as drop.sh: the level 0 is its folder p00, so what was run
#                   there (2n, 2, 2b, s0b, no tools) is not run again. Run it again to continue what is missing.
# REPORT_ONLY=1 bash wrong.sh          the tables again
# LEVELS="40" bash wrong.sh            one share (0, the KB as it is, is always there). N=300: fewer questions of 2wiki
# MODELS="Qwen/Qwen3-14B" bash wrong.sh   one model; BENCHES=2wiki bash wrong.sh: one benchmark
# METHODS=cog,tog2 DROP_DIR=$PWD/runs_wrong_methods MODELS="Qwen/Qwen3-14B" LEVELS="40" AGENTS=2b PLAIN=s0b bash wrong.sh
#                   Cognition on Graph and ToG-2 on the same wrong KB, in a folder of their own (their level 0 is run
#                   there again), so that this job shares no file with one that runs the agents
# What is read from the tables was fixed before the first run: README, "Facts stated wrongly", G1 to G4.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B Qwen/Qwen3-8B Qwen/Qwen3-4B"}
N_2WIKI=${N:-1000}                    # as in drop.sh
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/wrong_$(date +%m%d_%H%M).log") 2>&1
LEVELS=${LEVELS:-"40 20 60"}          # % of the facts that are stated wrongly; the level that is read first
BENCHES=${BENCHES:-"2wiki hotpot"}
FOLDER=${DROP_DIR:-$ROOT/runs_drop}   # the folder of drop.sh: p00 is shared, the levels here are w20, w40, w60
DROP_SEED=${DROP_SEED:-1}
WRONG_SEED=${WRONG_SEED:-1}
AGENTS=${AGENTS:-2n,2,2w,2b,2bw}      # at every level
PLAIN=${PLAIN-s0n,s0,s0b}             # without the KB: once, at level 0
METHODS=${METHODS:-none}              # cog,tog2: the two published methods, after the agents of each level
declare -A DATA=([hotpot]=data_hotpot [2wiki]=data) PORTS=([hotpot]=8110 [2wiki]=8100) SIZE=([hotpot]=${N_HOTPOT:-100000} [2wiki]=$N_2WIKI)
T0=$SECONDS; FAIL=0
for b in $BENCHES; do
  [ -n "${DATA[$b]+x}" ] || { echo "[wrong] STOP: no benchmark named $b (2wiki, hotpot)"; exit 1; }
done
for l in $LEVELS; do
  [ "$l" -gt 0 ] 2>/dev/null && [ "$l" -lt 100 ] || { echo "[wrong] STOP: a level is a number from 1 to 99, not $l (0 is always there)"; exit 1; }
done
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[wrong] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
size_of () { echo "${TRY_N:-${SIZE[$1]}}"; }
dir_of () {       # folder, benchmark, level, model
  if [ "$3" = 0 ]; then printf '%s/%s/p00/%s' "$1" "$2" "$(tag_of "$4")"; else printf '%s/%s/w%02d/%s' "$1" "$2" "$3" "$(tag_of "$4")"; fi
}

facts () {        # folder: what the KB says about each question's two facts at each level
  local b
  for b in $BENCHES; do
    "$PY" scripts/wrong_facts.py --data "${DATA[$b]}" --levels "$(echo $LEVELS | tr ' ' ,)" --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
      --split "$SPLIT" --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts_wrong.json" || return 1
  done
}
agents () {       # folder, model, benchmark, level, then options
  local conds=$AGENTS more=(--no-closed --wrong "$4" --wrong-seed "$WRONG_SEED")
  if [ "$4" = 0 ]; then conds=${PLAIN:+$PLAIN,}$AGENTS; more=(--drop 0 --drop-seed "$DROP_SEED"); fi      # level 0: the folder of drop.sh
  "$PY" scripts/run_model.py --data "${DATA[$3]}" --corpus own --retriever "http://localhost:${PORTS[$3]}" --model "$2" \
    --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$conds" --n "$(size_of "$3")" \
    --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" --flat "${more[@]}" "${@:5}"
}
methods () {      # folder, model, benchmark, level, then options
  [ "$METHODS" = none ] && return 0
  # (a fixed hash seed: their code goes through sets, whose order would change from run to run)
  PYTHONHASHSEED=0 "$PY" scripts/run_hosts.py --data "${DATA[$3]}" --retriever "http://localhost:${PORTS[$3]}" --code "$HOSTS_DIR" \
    --model "$2" --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$METHODS" \
    --workers "$HOST_WORKERS" "${@:5}"
}
judge () {        # folder, judge, benchmark, model, then options
  local d=() l; for l in 0 $LEVELS; do d+=("$(dir_of "$1" "$3" "$l" "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "${DATA[$3]}" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=(); for b in $BENCHES; do args+=("$b=${DATA[$b]}:$1/$b"); done
  local conds=$AGENTS; [ "$METHODS" = none ] || conds=$METHODS,$AGENTS
  "$PY" scripts/wrong_report.py --bench "${args[@]}" --conds "$conds" --plain "$PLAIN" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_wrong.md"; exit; fi

[ "$METHODS" = none ] || export GPU_MEM=${HOST_GPU_MEM:-0.90}          # room for the methods' encoder next to the model
UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in $BENCHES; do
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$b CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/wrong_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/wrong_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/wrong_data_$b.log" | tail -n 3
done

[ "$METHODS" = none ] || "$PY" scripts/get_hosts.py --out "$HOSTS_DIR" || stop "the code of the published methods"

one_model () {    # folder, model: every level and benchmark, the agents before the methods
  local f=$1 m=$2 b l
  for l in 0 $LEVELS; do
    for b in $BENCHES; do
      if agents "$f" "$m" "$b" "$l" --is-complete && methods "$f" "$m" "$b" "$l" --is-complete; then
        echo "[wrong] $b, $l % wrong: complete"; continue
      fi
      serve "$m" || { echo "[wrong] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[wrong] $(tag_of "$m"), $b, $l % of the KB stated wrongly  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$l" || agents "$f" "$m" "$b" "$l" || { echo "[wrong] $(tag_of "$m"), $b, $l %, agents: FAILED"; FAIL=1; continue; }
      methods "$f" "$m" "$b" "$l" && continue
      echo "[wrong] $(tag_of "$m"), $b, $l %, methods: once more for what is missing, with a new model server"
      stop_llm; CUR=""
      if serve "$m" && methods "$f" "$m" "$b" "$l"; then continue; fi
      echo "[wrong] $(tag_of "$m"), $b, $l %, methods: FAILED"; FAIL=1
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
    facts "${FOLDER}_wtry" || exit 1
    one_model "${FOLDER}_wtry" "$FIRST"; grade "${FOLDER}_wtry" "$FIRST" "$FIRST"
    report "${FOLDER}_wtry" --models "$(tag_of "$FIRST")" --try || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/wrong_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/wrong_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[wrong\] try" "$LOG_DIR/wrong_try.log"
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
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_wrong.md" || FAIL=1
echo "[wrong] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_wrong.md"
exit $FAIL
