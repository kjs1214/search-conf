#!/usr/bin/env bash
# bash why.sh       does an agent follow a wrong KB because the model does so, or because of what we told it? Three doubts about the
#                   findings of wrong.sh, one job: (1) our instruction opens with the KB and the screen shows it first: the agents
#                   2n and 2b told even-handedly, the passages first (2ne, 2be); (2) thinking was switched off: 2n, 2b and 2bw with
#                   Qwen3's thinking mode on; (3) the simplest rule was not tried: "when the KB and a passage disagree, go with
#                   the passage" (2t, 2bt). The KB as it is and with 40 % of its facts stated wrongly, the questions of wrong.sh.
#                   A folder of its own (runs_why): it only reads the folder of wrong.sh, so it can run next to it.
#                   Run it again to continue what is missing.
# REPORT_ONLY=1 bash why.sh            the tables again
# MODELS="Qwen/Qwen3-14B" bash why.sh  one model; BENCHES=2wiki bash why.sh: one benchmark; N=300: fewer questions of 2wiki
# THINK= bash why.sh                   without the part with thinking on; N_THINK=1000: on more questions
# What is read from the tables was fixed before the first run: README, "The model, or what it was told", W1 to W3.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_2WIKI=${N:-1000}                    # as in drop.sh
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each benchmark below has its own
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/why_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40                              # % of the facts that are stated wrongly
BENCHES=${BENCHES:-"2wiki hotpot"}
FOLDER=${WHY_DIR:-$ROOT/runs_why}
KB_RUNS=${KB_RUNS:-$ROOT/runs_drop}   # the folder of drop.sh and wrong.sh: read, never written
DROP_SEED=${DROP_SEED:-1}
WRONG_SEED=${WRONG_SEED:-1}
AGENTS=${AGENTS:-2ne,2be,2t,2bt}      # at both levels
THINK=${THINK-2n,2b,2bw}              # with thinking on, at 40 %, on the first N_THINK questions of 2wiki
THINK0=${THINK0:-2n,2b}               # and at 0 %
N_THINK=${N_THINK:-300}
THINK_WORKERS=${THINK_WORKERS:-64}
declare -A DATA=([hotpot]=data_hotpot [2wiki]=data) PORTS=([hotpot]=8110 [2wiki]=8100) SIZE=([hotpot]=${N_HOTPOT:-100000} [2wiki]=$N_2WIKI)
T0=$SECONDS; FAIL=0
for b in $BENCHES; do
  [ -n "${DATA[$b]+x}" ] || { echo "[why] STOP: no benchmark named $b (2wiki, hotpot)"; exit 1; }
done
case " $BENCHES " in *" 2wiki "*) ;; *) THINK=;; esac
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[why] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
size_of () { echo "${TRY_N:-${SIZE[$1]}}"; }
thinks () { [ -n "$THINK" ] && case "$1" in *Qwen3-*) return 0;; *) return 1;; esac; }          # only these have the switch
thinkers () { local m; for m in "$@"; do thinks "$m" && tag_of "$m"; done; return 0; }
dir_of () { printf '%s/%s/%s/%s' "$1" "$2" "$([ "$3" = 0 ] && echo p00 || printf 'w%02d' "$3")" "$(tag_of "$4")"; }      # folder, benchmark, level, model

facts () {        # folder: what the KB says about each question's two facts
  local b
  for b in $BENCHES; do
    "$PY" scripts/wrong_facts.py --data "${DATA[$b]}" --levels $LEVEL --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
      --split "$SPLIT" --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts_wrong.json" || return 1
  done
  [ -z "$THINK" ] || "$PY" scripts/wrong_facts.py --data data --levels $LEVEL --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
    --split "$SPLIT" --n "${TRY_N:-$N_THINK}" --sample-seed "$SEED" --out "$1/2wiki_think/facts_wrong.json"
}
world () { if [ "$1" = 0 ]; then echo "--drop 0 --drop-seed $DROP_SEED"; else echo "--wrong $1 --wrong-seed $WRONG_SEED"; fi; }
agents () {       # folder, model, benchmark, level, then options
  # shellcheck disable=SC2046
  "$PY" scripts/why_run.py --data "${DATA[$3]}" --corpus own --retriever "http://localhost:${PORTS[$3]}" --model "$2" \
    --out "$(dir_of "$1" "$3" "$4" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$AGENTS" --n "$(size_of "$3")" \
    --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$WORKERS" --flat --no-closed $(world "$4") "${@:5}"
}
thinking () {     # folder, model, level, then options
  # shellcheck disable=SC2046
  "$PY" scripts/why_run.py --thinking --data data --corpus own --retriever "http://localhost:${PORTS[2wiki]}" --model "$2" \
    --out "$(dir_of "$1" 2wiki_think "$3" "$2")" --base-url "http://localhost:$PORT/v1" --conds "$([ "$3" = 0 ] && echo "$THINK0" || echo "$THINK")" \
    --n "${TRY_N:-$N_THINK}" --split "$SPLIT" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$THINK_WORKERS" --flat --no-closed \
    $(world "$3") "${@:4}"
}
judge () {        # folder, judge, benchmark (or 2wiki_think), model, then options
  local d=() l; for l in 0 $LEVEL; do d+=("$(dir_of "$1" "$3" "$l" "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "${DATA[${3%_think}]}" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b args=() kb=() think=(); for b in $BENCHES; do args+=("$b=${DATA[$b]}:$1/$b"); kb+=("$b=$KB_RUNS/$b"); done
  [ -z "$THINK" ] || think=(--think "2wiki=data:$1/2wiki_think" --think-conds "$THINK" --think-conds0 "$THINK0")
  "$PY" scripts/why_report.py --bench "${args[@]}" --kb "${kb[@]}" ${think[@]+"${think[@]}"} --conds "$AGENTS" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_why.md"; exit; fi
"$PY" scripts/why_run.py --check || stop "the new texts are not what they should be"

UP=()             # the search servers this script has started
trap 'stop_llm; for p in ${UP[@]+"${UP[@]}"}; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "data and search"
for b in $BENCHES; do
  curl -sf "http://localhost:${PORTS[$b]}/health" >/dev/null 2>&1 || UP+=("${PORTS[$b]}")
  BENCH=$b CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/why_data_$b.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/why_data_$b.log"; stop "the data or the search of $b (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/why_data_$b.log" | tail -n 3
done

one_model () {    # folder, model: the four conditions first, then the part with thinking on
  local f=$1 m=$2 b l
  for l in $LEVEL 0; do
    for b in $BENCHES; do
      if agents "$f" "$m" "$b" "$l" --is-complete; then echo "[why] $b, $l % wrong: complete"; continue; fi
      serve "$m" || { echo "[why] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[why] $(tag_of "$m"), $b, $l % of the KB stated wrongly  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$m" "$b" "$l" || agents "$f" "$m" "$b" "$l" || { echo "[why] $(tag_of "$m"), $b, $l %, agents: FAILED"; FAIL=1; }
    done
  done
  thinks "$m" || { [ -z "$THINK" ] || echo "[why] $(tag_of "$m") has no thinking mode: that part is left out"; return 0; }
  for l in $LEVEL 0; do
    if thinking "$f" "$m" "$l" --is-complete; then echo "[why] 2wiki, thinking on, $l % wrong: complete"; continue; fi
    serve "$m" || { echo "[why] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
    echo "[why] $(tag_of "$m"), 2wiki, thinking on, $l % of the KB stated wrongly  ($(( (SECONDS - T0) / 60 )) min)"
    thinking "$f" "$m" "$l" || thinking "$f" "$m" "$l" || { echo "[why] $(tag_of "$m"), thinking on, $l %: FAILED"; FAIL=1; }
  done
}
grade () {        # folder, judge, model
  local b more=; thinks "$3" && more=2wiki_think
  for b in $BENCHES $more; do
    judge "$1" "$2" "$b" "$3" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    judge "$1" "$2" "$b" "$3" || judge "$1" "$2" "$b" "$3" || FAIL=1
  done
}

if [ -z "${NO_TRY:-}" ]; then
  FIRST=${TRY_MODEL:-$(set -- $MODELS; echo "$1")}
  step "a small try: 2 questions of each benchmark, every condition, with $(tag_of "$FIRST") alone"
  ( TRY_N=2
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try --think-models $(thinkers "$FIRST") || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/why_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/why_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[why\] try" "$LOG_DIR/why_try.log"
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
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_why.md" || FAIL=1
echo "[why] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_why.md"
exit $FAIL
