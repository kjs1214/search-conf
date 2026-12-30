#!/usr/bin/env bash
# bash drop.sh      how the answers change when 20, 40 and 60 % of the KB's facts are deleted: Cognition on Graph, ToG-2 and
#                   two agents of ours (2: the KB first, then the passages; 2b: both in every step), both benchmarks, own
#                   paragraphs. The same questions and the same deleted facts for every method. Run it again to continue
#                   what is missing.
# REPORT_ONLY=1 bash drop.sh           the tables again
# LEVELS="0 60" bash drop.sh           other shares (0: the KB as it is). N=300 bash drop.sh: fewer questions of 2wiki
# MODELS="Qwen/Qwen3-14B" bash drop.sh one model; BENCHES=2wiki bash drop.sh: one benchmark
# METHODS=none AGENTS=2n,2,2b bash drop.sh    the agents alone, without the two published methods; 2n is 2 without its rule
#                                           (the model with the tools and no word on how to use them)
# BENCHES="2wiki_all hotpot_all" METHODS=none bash drop.sh   every question of the two development sets, of every type
#                                           (scripts/build_all.py), not only the chain questions. Their development halves:
#                                           4,972 and 2,961 questions; N_2WIKI_ALL=2000 N_HOTPOT_ALL=1000 for fewer. The two
#                                           published methods need a question's entities, so they stay with the chain questions
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_2WIKI=${N:-1000}                    # questions of 2wiki: the first of dev, whatever their category. HotpotQA: all 295 of dev
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/drop_$(date +%m%d_%H%M).log") 2>&1
LEVELS=${LEVELS:-"0 60 20 40"}        # % of the facts that are deleted; the two ends first
BENCHES=${BENCHES:-"2wiki hotpot"}
FOLDER=${DROP_DIR:-$ROOT/runs_drop}
DROP_SEED=${DROP_SEED:-1}
AGENTS=${AGENTS:-2,2b}                # at every level
PLAIN=${PLAIN:-s0b}                   # without the KB: once
METHODS=${METHODS:-cog,tog2}           # none: the agents alone
declare -A DATA=([hotpot]=data_hotpot [2wiki]=data [hotpot_all]=data_hotpot_all [2wiki_all]=data_all) \
  PORTS=([hotpot]=8110 [2wiki]=8100 [hotpot_all]=8110 [2wiki_all]=8100) \
  SIZE=([hotpot]=${N_HOTPOT:-100000} [2wiki]=$N_2WIKI [hotpot_all]=${N_HOTPOT_ALL:-100000} [2wiki_all]=${N_2WIKI_ALL:-100000})
T0=$SECONDS; FAIL=0
for b in $BENCHES; do
  [ -n "${DATA[$b]+x}" ] || { echo "[drop] STOP: no benchmark named $b (2wiki, hotpot, 2wiki_all, hotpot_all)"; exit 1; }
  case "$b" in *_all) [ "$METHODS" = none ] || { echo "[drop] STOP: $b has questions of every type; the published methods need a question's entities. Add METHODS=none"; exit 1; };; esac
done
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[drop] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
size_of () { echo "${TRY_N:-${SIZE[$1]}}"; }
dir_of () { printf '%s/%s/p%02d/%s' "$1" "$2" "$3" "$(tag_of "$4")"; }          # folder, benchmark, level, model
ends () { echo $LEVELS | tr ' ' '\n' | sort -n | sed -n '1p;$p' | tr '\n' ' '; }

facts () {        # folder: which of each question's two facts the KB has at each level
  local b
  for b in $BENCHES; do
    "$PY" scripts/drop_facts.py --data "${DATA[$b]}" --levels "$(echo $LEVELS | tr ' ' ,)" --seed "$DROP_SEED" --split "$SPLIT" \
      --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts.json" || return 1
  done
}
agents () {       # folder, model, benchmark, level, then options
  local conds=$AGENTS more=(--no-closed)
  if [ "$4" = "$(set -- $(ends); echo "$1")" ]; then conds=$PLAIN,$AGENTS; more=(); fi      # what does not use the KB: at the first level only
  "$PY" scripts/run_model.py --data "${DATA[$3]}" --corpus own --retriever "http://localhost:${PORTS[$3]}" --model "$2" \
    --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$conds" --n "$(size_of "$3")" \
    --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" --flat --drop "$4" \
    --drop-seed "$DROP_SEED" ${more[@]+"${more[@]}"} "${@:5}"
}
methods () {      # folder, model, benchmark, level, then options
  [ "$METHODS" = none ] && return 0
  # (a fixed hash seed: their code goes through sets, whose order would change from run to run)
  PYTHONHASHSEED=0 "$PY" scripts/run_hosts.py --data "${DATA[$3]}" --retriever "http://localhost:${PORTS[$3]}" --code "$HOSTS_DIR" \
    --model "$2" --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$METHODS" \
    --workers "$HOST_WORKERS" "${@:5}"
}
judge () {        # folder, judge, benchmark, model, then options
  local d=() l; for l in $LEVELS; do d+=("$(dir_of "$1" "$3" "$l" "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "${DATA[$3]}" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=(); for b in $BENCHES; do args+=("$b=${DATA[$b]}:$1/$b"); done
  local conds=$AGENTS; [ "$METHODS" = none ] || conds=$METHODS,$AGENTS
  "$PY" scripts/drop_report.py --bench "${args[@]}" --conds "$conds" --plain "$PLAIN" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report.md"; exit; fi

export GPU_MEM=${HOST_GPU_MEM:-0.90}          # room for the methods' encoder next to the model
UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in $BENCHES; do
  base=${b%_all}                      # 2wiki_all and hotpot_all: the passages, the KB and the search server of the benchmark
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$base CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/drop_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/drop_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/drop_data_$b.log" | tail -n 3
  if [ "$b" != "$base" ]; then
    "$PY" scripts/build_all.py --bench "$base" --data "${DATA[$base]}" --out "${DATA[$b]}" || stop "the questions of $b"
  fi
done
[ "$METHODS" = none ] || "$PY" scripts/get_hosts.py --out "$HOSTS_DIR" || stop "the code of the published methods"

one_model () {    # folder, model: every level and benchmark, the agents before the methods
  local f=$1 m=$2 b l
  for l in $LEVELS; do
    for b in $BENCHES; do
      if agents "$f" "$m" "$b" "$l" --is-complete && methods "$f" "$m" "$b" "$l" --is-complete; then
        echo "[drop] $b, $l % deleted: complete"; continue
      fi
      serve "$m" || { echo "[drop] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[drop] $(tag_of "$m"), $b, $l % of the KB deleted  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$l" || agents "$f" "$m" "$b" "$l" || { echo "[drop] $(tag_of "$m"), $b, $l %, agents: FAILED"; FAIL=1; continue; }
      methods "$f" "$m" "$b" "$l" && continue
      echo "[drop] $(tag_of "$m"), $b, $l %, methods: once more for what is missing, with a new model server"
      stop_llm; CUR=""
      if serve "$m" && methods "$f" "$m" "$b" "$l"; then continue; fi
      echo "[drop] $(tag_of "$m"), $b, $l %, methods: FAILED"; FAIL=1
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
  step "a small try: 2 questions of each benchmark, the two ends of the range, every method, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; LEVELS=$(ends)
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/drop_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/drop_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[drop\] try" "$LOG_DIR/drop_try.log"
fi

step "which facts are deleted"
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
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report.md" || FAIL=1
echo "[drop] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report.md"
exit $FAIL
