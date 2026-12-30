#!/usr/bin/env bash
# bash think.sh     with thinking on an agent hardly follows a wrong KB any more (why.sh, W2) and says "unknown" instead. Is what was
#                   lost won back? The first 300 questions of 2wiki, thinking on: the ceiling (40 % of the facts deleted), the agent
#                   without the KB, and everything a prompt can do at once (go with the passage, always answer). It reads the folders
#                   of drop.sh, wrong.sh and why.sh and writes only its own (runs_think), so it can run next to them.
#                   Run it again to continue what is missing.
# REPORT_ONLY=1 bash think.sh            the tables again
# MODELS="Qwen/Qwen3-14B" bash think.sh  one model; N_THINK=1000: on more questions
# What is read from the tables was fixed before the first run: README, "With thinking on, is it won back?", K1 to K3.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/think_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40
FOLDER=${THINK_DIR:-$ROOT/runs_think}
KB_RUNS=${KB_RUNS:-$ROOT/runs_drop}; WHY=${WHY_DIR:-$ROOT/runs_why}          # read, never written
DROP_SEED=${DROP_SEED:-1}; WRONG_SEED=${WRONG_SEED:-1}
N_THINK=${N_THINK:-300}; THINK_WORKERS=${THINK_WORKERS:-64}
declare -A ON=([w40]=2bt,2btg,2bg [p40]=2b,2n,2bg [p00]=2bg,2btg,2bt,s0b) OFF=([w40]=2bg,2btg [p40]=2bg [p00]=2bg,2btg)
WORLDS="w40 p40 p00"
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[think] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
for m in $MODELS; do case "$m" in *Qwen3-*) ;; *) stop "$m has no thinking mode to switch";; esac; done
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; p40) echo "--drop $LEVEL --drop-seed $DROP_SEED";;
           *) echo "--wrong $LEVEL --wrong-seed $WRONG_SEED";; esac; }
facts () {        # folder
  "$PY" scripts/wrong_facts.py --data data --levels $LEVEL --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" --split "$SPLIT" \
    --n "${TRY_N:-$N_THINK}" --sample-seed "$SEED" --out "$1/facts_wrong.json"
}
agents () {       # folder, on or off, model, world, then options
  local conds; if [ "$2" = on ]; then conds=${ON[$4]}; else conds=${OFF[$4]}; fi
  # shellcheck disable=SC2046
  "$PY" scripts/think_run.py $([ "$2" = on ] && echo --thinking) --data data --corpus own --retriever "http://localhost:8100" --model "$3" \
    --out "$1/$2/$4/$(tag_of "$3")" --base-url "http://localhost:$PORT/v1" --conds "$conds" --n "${TRY_N:-$N_THINK}" --split "$SPLIT" \
    --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$THINK_WORKERS" --flat --no-closed $(world "$4") "${@:5}"
}
judge () {        # folder, judge, model, then options
  local d=() x w; for x in on off; do for w in $WORLDS; do d+=("$1/$x/$w/$(tag_of "$3")"); done; done
  "$PY" scripts/judge.py "${d[@]}" --data data --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:4}"
}
report () { "$PY" scripts/think_report.py --data data --runs "$1" --kb "$KB_RUNS/2wiki" --why "$WHY" "${@:2}"; }
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_think.md"; exit; fi
"$PY" scripts/think_run.py --check || stop "the new texts are not what they should be"

UP=
trap 'stop_llm; [ -z "$UP" ] || pkill -f "scripts/retriever_server.py .*--port 8100" 2>/dev/null' EXIT
step "data and search"
curl -sf "http://localhost:8100/health" >/dev/null 2>&1 || UP=1
BENCH=2wiki CORPORA=own PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/think_data.log" 2>&1 \
  || { tail -n 40 "$LOG_DIR/think_data.log"; stop "the data or the search (above: the last lines of its log)"; }
grep -E "^\[(search|run)\]" "$LOG_DIR/think_data.log" | tail -n 2

one_model () {    # folder, model: what decides first
  local f=$1 m=$2 x w
  for x in on off; do
    for w in $WORLDS; do
      if agents "$f" "$x" "$m" "$w" --is-complete; then echo "[think] thinking $x, $w: complete"; continue; fi
      serve "$m" || { echo "[think] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[think] $(tag_of "$m"), thinking $x, $w  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$x" "$m" "$w" || agents "$f" "$x" "$m" "$w" || { echo "[think] $(tag_of "$m"), thinking $x, $w: FAILED"; FAIL=1; }
    done
  done
}
grade () {        # folder, judge, model
  judge "$1" "$2" "$3" --is-complete && { echo "[judge] complete"; return; }
  serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
  judge "$1" "$2" "$3" || judge "$1" "$2" "$3" || FAIL=1
}

if [ -z "${NO_TRY:-}" ]; then
  FIRST=$(set -- $MODELS; echo "$1")
  step "a small try: 2 questions, every condition, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    want=(); for w in $WORLDS; do want+=("on:$w=${ON[$w]}" "off:$w=${OFF[$w]}"); done
    "$PY" scripts/think_report.py --data data --runs "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try --want "${want[@]}" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/think_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/think_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[think\] try" "$LOG_DIR/think_try.log" | tail -n 3
fi

step "which facts are stated wrongly"
facts "$FOLDER" || stop "the facts"
for m in $MODELS; do
  step "$(tag_of "$m")"
  one_model "$FOLDER" "$m"
  step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
  grade "$FOLDER" "$JUDGE" "$m"
  report "$FOLDER" --models $(names $MODELS) || FAIL=1
done
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_think.md" || FAIL=1
echo "[think] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_think.md"
exit $FAIL
