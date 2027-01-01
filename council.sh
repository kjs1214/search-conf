#!/usr/bin/env bash
# bash council.sh   the method (2c) and its strong opponent (2bg, which thinks and has to answer) on the same questions: go or stop.
#                   The method: under the KB's tool sits a council of three witnesses who are heard one by one, none knowing what the others
#                   said: the KB, the passages, and the model without any source. The tool hands over what they agree on (gaps/council.py).
#                   The agent is that of the jobs before and is told the same words: 2c is 2b, 2cg is 2bg, with the council underneath.
#                   2wiki, PopQA and SimpleQuestions, the first 300 questions of each, the KB as it is and with 40 % of its facts wrong.
#                   It reads runs_drop, runs_why, runs_think, runs_onehop and runs_onehop_think and writes only its own folder
#                   (runs_council), so it can run next to the other jobs. Needs 65 GB of memory for the index of wiki-18.
#                   After each model the tables, and under them the two side by side. Run it again to continue.
# REST=1 bash council.sh                      the same first, then the rest: 2cg (C4) and three councils that lack a part (2ct, 2cv, 2ch)
# REPORT_ONLY=1 bash council.sh               the tables again
# MODELS="Qwen/Qwen3-14B" BENCHES=popqa bash council.sh      one model, one set
# FIRST=1000 bash council.sh                  the same on 1,000 questions of each
# What is read from the tables was fixed before the first run: README, "The council", C1 to C4.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/council_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40; WORLDS="w$LEVEL p00"
BENCHES=${BENCHES:-"2wiki popqa simpleq"}
FOLDER=${COUNCIL_DIR:-$ROOT/runs_council}
DROP=${DROP_DIR:-$ROOT/runs_drop}; WHY=${WHY_DIR:-$ROOT/runs_why}; THINKS=${THINK_DIR:-$ROOT/runs_think}           # read, never written
ONE=${ONEHOP_DIR:-$ROOT/runs_onehop}; ONE_ON=${ONEHOP_THINK_DIR:-$ROOT/runs_onehop_think}
DROP_SEED=${DROP_SEED:-1}; WRONG_SEED=${WRONG_SEED:-1}
N_ALL=1000; FIRST=${FIRST:-300}       # the samples of the other jobs, and how many of their first questions are run here
PLAIN=2c; RIVAL=${RIVAL-2bg}          # the method; its opponent, made here only where the other jobs do not have it
if [ -n "${REST:-}" ]; then THINK=${THINK-2cg}; MORE=${MORE-2ct,2cv,2ch}; else THINK=${THINK:-}; MORE=${MORE:-}; fi
AUDIT=${AUDIT:-600}                   # facts of the KB, picked at random, on which the witnesses are tested first
COUNCIL_WORKERS=${COUNCIL_WORKERS:-64}
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[council] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
for b in $BENCHES; do case $b in 2wiki|popqa|simpleq) ;; *) stop "no set named $b (2wiki, popqa, simpleq)";; esac; done
[ -z "$THINK$RIVAL" ] || for m in $MODELS; do case "$m" in *Qwen3-*) ;; *) stop "$m has no thinking mode to switch: RIVAL= THINK= bash council.sh";; esac; done
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; *) echo "--wrong $LEVEL --wrong-seed $WRONG_SEED";; esac; }
data_of () { if [ "$1" = 2wiki ]; then echo data; else echo "data_$1"; fi; }
split_of () { if [ "$1" = 2wiki ]; then echo "$SPLIT"; else echo test; fi; }

agents () {       # folder, off or on (thinking), model, set, world, conditions, then options
  local corpus=wiki18 port=8101 more=(--one-fact); [ "$4" = 2wiki ] && corpus=own port=8100 more=()
  [ "$2" = on ] && more+=(--thinking)
  # shellcheck disable=SC2046
  "$PY" scripts/council_run.py ${more[@]+"${more[@]}"} --council "$1/checks/$corpus/$5/$(tag_of "$3")" --audit "$AUDIT" \
    --data "$(data_of "$4")" --corpus own --retriever "http://localhost:$port" --model "$3" --out "$1/$2/$4/$5/$(tag_of "$3")" \
    --base-url "http://localhost:$PORT/v1" --conds "$6" --n "$N_ALL" --first "$FIRST" --split "$(split_of "$4")" --seed "$SEED" \
    --topk "$TOPK" --budget "$BUDGET" --workers "$COUNCIL_WORKERS" --flat --no-closed $(world "$5") "${@:7}"
}
judge () {        # folder, judge, model, set, then options
  local d=() x w; for x in off on; do for w in $WORLDS; do d+=("$1/$x/$4/$w/$(tag_of "$3")"); done; done
  "$PY" scripts/judge.py "${d[@]}" --data "$(data_of "$4")" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b sets=() facts=(); for b in $BENCHES; do
    if [ "$b" = 2wiki ]; then sets+=("$b=data:$SPLIT:$DROP/2wiki,$WHY/2wiki_think,$THINKS/on,$1/off/$b,$1/on/$b"); facts+=("$b=$DROP/2wiki/facts_wrong.json")
    else sets+=("$b=data_$b:test:$ONE/$b,$ONE_ON/$b,$1/off/$b,$1/on/$b"); facts+=("$b=$ONE/$b/facts_onehop.json"); fi
  done
  "$PY" scripts/council_report.py --set "${sets[@]}" --facts "${facts[@]}" --seed "$SEED" "${@:2}"
}
tables () {       # all of them, and at the end once more the method and its opponent
  # shellcheck disable=SC2046,SC2086
  report "$1" --mine "$1" --checks "$1/checks" --kg data/kg --wrong-seed "$WRONG_SEED" --models $(names $MODELS) --first "$FIRST" --out "$1/report_council.md" || return 1
  echo; echo "==== THE METHOD AND THE STRONG OPPONENT ===="
  sed -n '/^C2, go or stop/,/^40 % wrong:/p' "$1/report_council.md"
}
if [ -n "${REPORT_ONLY:-}" ]; then tables "$FOLDER"; exit; fi
"$PY" scripts/council_run.py --check || stop "the texts and the weighing are not what they should be"

UP=
trap 'stop_llm; for p in $UP; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "the KB, the passages and their searches (the index of wiki-18 takes minutes to load)"
for p in 8100 8101; do curl -sf "http://localhost:$p/health" >/dev/null 2>&1 || UP="$UP $p"; done
corpora=; case " $BENCHES " in *" 2wiki "*) corpora=own;; esac
case " $BENCHES " in *" popqa "*|*" simpleq "*) corpora="$corpora wiki18";; esac
BENCH=2wiki CORPORA=$corpora PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/council_data.log" 2>&1 \
  || { tail -n 40 "$LOG_DIR/council_data.log"; stop "the data or a search (above: the last lines of its log)"; }
grep -E "^\[(search|run)\]" "$LOG_DIR/council_data.log" | tail -n 5
one=; for b in $BENCHES; do [ "$b" = 2wiki ] || one="$one $b"; done
# shellcheck disable=SC2086
[ -z "$one" ] || "$PY" scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --sets $one || stop "the questions"

one_model () {    # folder, off or on, model, conditions; "opponent" is $RIVAL, where its answers are not there yet
  local f=$1 x=$2 m=$3 b w c
  for b in $BENCHES; do
    c=$4
    if [ "$c" = opponent ]; then
      c=$RIVAL
      if report "$f" --models "$(tag_of "$m")" --first "$FIRST" --has "$b" "$(tag_of "$m")" "$c"; then
        echo "[council] $b: the answers of $c for $(tag_of "$m") are there already"; continue
      fi
      echo "[council] $b: no answers of $c for $(tag_of "$m") yet, so they are made here"
    fi
    for w in $WORLDS; do
      if agents "$f" "$x" "$m" "$b" "$w" "$c" --is-complete; then echo "[council] $b, $w, thinking $x, $c: complete"; continue; fi
      serve "$m" || { echo "[council] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
      echo "[council] $(tag_of "$m"), $b, $w, thinking $x, $c  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$x" "$m" "$b" "$w" "$c" || agents "$f" "$x" "$m" "$b" "$w" "$c" \
        || { echo "[council] $(tag_of "$m"), $b, $w, thinking $x: FAILED"; FAIL=1; }
    done
  done
}
grade () {        # folder, judge, model
  local b
  for b in $BENCHES; do
    judge "$1" "$2" "$3" "$b" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    judge "$1" "$2" "$3" "$b" || judge "$1" "$2" "$3" "$b" || FAIL=1
  done
}
called () { case $1 in "$PLAIN") echo "THE METHOD ($1)";; opponent) echo "THE STRONG OPPONENT ($RIVAL)";; *) echo "$1";; esac; }
stage () {        # "off:conditions" or "on:conditions", or both, then models: each model, its judge, the tables so far
  local m part
  for m in "${@:2}"; do
    for part in $1; do
      step "$(tag_of "$m"), thinking ${part%%:*}: $(called "${part#*:}"), the first $FIRST questions of each set"
      one_model "$FOLDER" "${part%%:*}" "$m" "${part#*:}"
    done
    step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
    grade "$FOLDER" "$JUDGE" "$m"
    step "the tables so far"
    tables "$FOLDER" || FAIL=1
  done
}

if [ -z "${NO_TRY:-}" ]; then
  one=$(set -- $MODELS; echo "$1")
  step "a small try: 2 questions of each set, every condition, with $(tag_of "$one") alone"
  ( FIRST=2; AUDIT=40; f=${FOLDER}_try; want=()
    for c in ${PLAIN//,/ } ${MORE//,/ }; do want+=("$c:off"); done; for c in $RIVAL ${THINK//,/ }; do want+=("$c:on"); done
    one_model "$f" off "$one" "$PLAIN${MORE:+,$MORE}"
    [ -z "$RIVAL" ] || one_model "$f" on "$one" opponent
    [ -z "$THINK" ] || one_model "$f" on "$one" "$THINK"
    grade "$f" "$one" "$one"
    report "$f" --models "$(tag_of "$one")" --first 2 --try --want "${want[@]}" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/council_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/council_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[council\] try" "$LOG_DIR/council_try.log" | tail -n 5
fi

# first the method and its opponent, model by model: that decides. Then the rest, if it was asked for, beginning with the model that is still up
back=; for m in $MODELS; do back="$m $back"; done
# shellcheck disable=SC2086
stage "off:$PLAIN ${RIVAL:+on:opponent}" $MODELS
# shellcheck disable=SC2086
[ -z "$THINK$MORE" ] || stage "${THINK:+on:$THINK} ${MORE:+off:$MORE}" $back
stop_llm
step "REPORT"
tables "$FOLDER" || FAIL=1
echo "[council] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_council.md"
exit $FAIL
