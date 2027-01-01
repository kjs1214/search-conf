#!/usr/bin/env bash
# bash more.sh      more questions and more damage.
#                   MuSiQue: people wrote its questions, each needs two facts, and here the KB states both (552 questions); all of
#                   Wikipedia is searched (wiki-18 with E5). On MuSiQue, PopQA and SimpleQuestions the KB with 20, 40 and 60 % of its
#                   facts deleted or stated wrongly: where does it stop paying off? And the questions of wrong_all.sh (2WikiMultiHopQA
#                   and HotpotQA, every type) with 40 % of the facts deleted, next to the 40 % stated wrongly.
#                   What onehop.sh and wrong_all.sh have run is read from runs_onehop and runs_wrong_all and not run again; where it is
#                   not there, for another model say, it is run here. Those folders are never written: everything goes to runs_more.
#                   At the end MuSiQue with Qwen3's thinking on. Needs 65 GB of memory for the index of wiki-18. Run it again to continue.
# REPORT_ONLY=1 bash more.sh               the tables again
# MODELS="Qwen/Qwen3-14B" bash more.sh     one model (one job a model: give each its LOG_DIR, the second ten minutes after the first)
# LEVELS="40 60" bash more.sh              fewer shares; BENCHES=musique: one set; THINK= bash more.sh: without the thinking at the end
# What is read from the tables was fixed before the first run: README, "MuSiQue, and more damage", N1 to N6.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
N_ONE=${N:-1000}                      # questions of PopQA and of SimpleQuestions: as many as onehop.sh ran
N_TWO=${N_MUSIQUE:-1000}              # of MuSiQue: it has 552
N_2WIKI=${N_2WIKI_ALL:-1000} N_HOTPOT=${N_HOTPOT_ALL:-500}      # as many as wrong_all.sh ran
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/more_$(date +%m%d_%H%M).log") 2>&1
LEVELS=${LEVELS:-"40 60 20"}          # % of the facts, in this order
BENCHES=${BENCHES:-"musique 2wiki_all hotpot_all popqa simpleq"}
FOLDER=${MORE_DIR:-$ROOT/runs_more}
ONE=${ONEHOP_DIR:-$ROOT/runs_onehop}; EVERY=${ALL_DIR:-$ROOT/runs_wrong_all}           # read, never written
DROP_SEED=${DROP_SEED:-1}; WRONG_SEED=${WRONG_SEED:-1}      # the worlds of drop.sh, wrong.sh, onehop.sh and wrong_all.sh
AS_IS=s0n,s0b,2n,2b; DAMAGED=2n,2b    # the first two do not use the KB
THINK=${THINK-2b}; ON_WORLDS="w40 p00"  # with thinking on, on MuSiQue: 40 % wrong and the KB as it is
ONE_WORKERS=${ONE_WORKERS:-64}
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[more] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
has () { case " $1 " in *" $2 "*) return 0;; *) return 1;; esac; }          # list, word
for b in $BENCHES; do has "musique 2wiki_all hotpot_all popqa simpleq" "$b" || stop "no set named $b (musique, 2wiki_all, hotpot_all, popqa, simpleq)"; done
for l in $LEVELS; do [ "$l" -gt 9 ] 2>/dev/null && [ "$l" -lt 100 ] || stop "a share is a number from 10 to 99, not $l (0 is always there)"; done
has "$BENCHES" musique && has "$LEVELS" 40 || THINK=
if ! has "$LEVELS" 40; then BENCHES=$(for b in $BENCHES; do case $b in *_all) ;; *) printf '%s ' "$b";; esac; done); fi     # these at 40 % only
worlds () { local l; echo p00; for l in $LEVELS; do echo "w$l p$l"; done; }
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; p*) echo "--drop ${1#p} --drop-seed $DROP_SEED --no-closed";;
           *) echo "--wrong ${1#w} --wrong-seed $WRONG_SEED --no-closed";; esac; }
conds_of () { if [ "$1" = p00 ]; then echo "$AS_IS"; else echo "$DAMAGED"; fi; }
data_of () { case $1 in 2wiki_all) echo data_all;; hotpot_all) echo data_hotpot_all;; *) echo "data_$1";; esac; }
split_of () { case $1 in *_all) echo "$SPLIT";; *) echo test;; esac; }
port_for () { case $1 in 2wiki_all) echo 8100;; hotpot_all) echo 8110;; *) echo 8101;; esac; }         # where run.sh puts the searches
made_by () { case $1 in *_all) echo "$EVERY";; popqa|simpleq) echo "$ONE";; esac; }
size_of () {
  if [ -n "${TRY_N:-}" ]; then echo "$TRY_N"; return; fi
  case $1 in musique) echo "$N_TWO";; 2wiki_all) echo "$N_2WIKI";; hotpot_all) echo "$N_HOTPOT";; *) echo "$N_ONE";; esac
}

facts () {        # folder: what the KB says about each question's facts in each world
  local b l
  for b in $BENCHES; do
    case $b in
      musique) "$PY" scripts/twofact_facts.py --data data_musique --levels "$(echo $LEVELS | tr ' ' ,)" --wrong-seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
                 --n "$(size_of $b)" --sample-seed "$SEED" --out "$1/$b/facts.json" || return 1;;
      *_all) "$PY" scripts/drop_facts.py --data "$(data_of "$b")" --levels 0,40 --seed "$DROP_SEED" --split "$SPLIT" --n "$(size_of "$b")" \
               --sample-seed "$SEED" --out "$1/$b/facts.json" || return 1;;
      *) for l in $LEVELS; do
           "$PY" scripts/onehop_facts.py --data "data_$b" --level "$l" --wrong-seed "$WRONG_SEED" --drop-seed "$DROP_SEED" \
             --n "$(size_of "$b")" --sample-seed "$SEED" --out "$1/$b/facts_$l.json" || return 1
         done;;
    esac
  done
}
agents () {       # folder, model, set (musique_on: MuSiQue with thinking), world, conditions, then options
  local b=${3%_on} run=scripts/onehop_run.py more=()
  case $b in musique) run=scripts/twofact_run.py;; *_all) run=scripts/run_model.py;; esac
  [ "$b" = "$3" ] || more=(--thinking --no-closed)
  # shellcheck disable=SC2046
  "$PY" $run ${more[@]+"${more[@]}"} --data "$(data_of "$b")" --corpus own --retriever "http://localhost:$(port_for "$b")" --model "$2" \
    --out "$1/$3/$4/$(tag_of "$2")" --base-url "http://localhost:$PORT/v1" --conds "$5" --n "$(size_of "$b")" \
    --split "$(split_of "$b")" --seed "$SEED" --topk "$TOPK" --budget "$BUDGET" --workers "$ONE_WORKERS" --flat $(world "$4") "${@:6}"
}
judge () {        # folder, judge, set, model, then options
  local d=() w; for w in $(worlds); do d+=("$1/$3/$w/$(tag_of "$4")"); done
  [ "$3" != musique ] || for w in $ON_WORLDS; do d+=("$1/musique_on/$w/$(tag_of "$4")"); done
  "$PY" scripts/judge.py "${d[@]}" --data "$(data_of "$3")" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b made args=()
  for b in $BENCHES; do
    made=$(made_by "$b"); [ -z "${TRY_N:-}" ] || made=
    args+=("$b=$(data_of "$b"):$1/$b${made:+:$made/$b}")
  done
  "$PY" scripts/more_report.py --bench "${args[@]}" --levels "$(echo $LEVELS | tr ' ' ,)" --wrong-seed "$WRONG_SEED" "${@:2}"
}
if [ -n "${REPORT_ONLY:-}" ]; then report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_more.md"; exit; fi
"$PY" scripts/twofact_run.py --check || stop "what counts as a passage that states a fact"

UP=
trap 'stop_llm; for p in $UP; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "the KB, the passages and their searches (the index of wiki-18 takes minutes to load)"
for p in $(for b in $BENCHES; do port_for "$b"; done | sort -u); do curl -sf "http://localhost:$p/health" >/dev/null 2>&1 || UP="$UP $p"; done
ready () {        # benchmark, corpora: the data, the index and the search server
  BENCH=$1 CORPORA=$2 PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/more_data_$1.log" 2>&1 \
    || { tail -n 40 "$LOG_DIR/more_data_$1.log"; stop "the data or a search of $1 (above: the last lines of its log)"; }
  grep -E "^\[(search|run)\]" "$LOG_DIR/more_data_$1.log" | tail -n "$3"
}
corpora=; has "$BENCHES" 2wiki_all && corpora=own
if has "$BENCHES" musique || has "$BENCHES" popqa || has "$BENCHES" simpleq; then corpora="$corpora wiki18"; fi
[ -z "$corpora" ] || ready 2wiki "$corpora" 5
if has "$BENCHES" hotpot_all; then ready hotpot own 3; fi
questions () {
  local b one=()
  for b in $BENCHES; do
    case $b in
      musique) "$PY" scripts/musique_data.py --kg data/kg --passages data/corpus.wiki18.json --out data_musique || return 1;;
      2wiki_all) "$PY" scripts/build_all.py --bench 2wiki --data data --out data_all || return 1;;
      hotpot_all) "$PY" scripts/build_all.py --bench hotpot --data data_hotpot --out data_hotpot_all || return 1;;
      *) one+=("$b");;
    esac
  done
  [ ${#one[@]} = 0 ] || "$PY" scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --sets "${one[@]}"
}
questions || { sleep 30; questions; } || stop "the questions"          # once more: another job may be writing the same files

one_model () {    # folder, model: every set in every world, the first share on every set before the next
  local f=$1 m=$2 w b
  for w in $(worlds); do for b in $BENCHES; do
    case "$b,$w" in *_all,p00|*_all,?40) ;; *_all,*) continue;; esac          # every type of question: at 40 % only
    one_world "$f" "$m" "$b" "$w" "$(conds_of "$w")" || return 1
  done; done
  [ -n "$THINK" ] || return 0
  case "$m" in *Qwen3-*) ;; *) echo "[more] $(tag_of "$m") has no thinking mode to switch on"; return 0;; esac
  for w in $ON_WORLDS; do one_world "$f" "$m" musique_on "$w" "$THINK" || return 1; done
}
one_world () {    # folder, model, set, world, conditions
  local f=$1 m=$2 b=$3 w=$4 c=$5 made; made=$(made_by "$b")
  if [ -n "$made" ] && [ -z "${TRY_N:-}" ] && report "$f" --there "$b" "$w" "$(tag_of "$m")" "$c" >/dev/null 2>&1; then
    echo "[more] $b, $w: in $(basename "$made") already"; return 0
  fi
  if agents "$f" "$m" "$b" "$w" "$c" --is-complete; then echo "[more] $b, $w: complete"; return 0; fi
  serve "$m" || { echo "[more] $(tag_of "$m"): FAILED (server)"; FAIL=1; return 1; }
  echo "[more] $(tag_of "$m"), $b, $w, $c  ($(( (SECONDS - T0) / 60 )) min)"
  agents "$f" "$m" "$b" "$w" "$c" || agents "$f" "$m" "$b" "$w" "$c" || { echo "[more] $(tag_of "$m"), $b, $w: FAILED"; FAIL=1; }
  return 0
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
  step "a small try: 2 questions of each set, every condition, one share, with $(tag_of "$FIRST") alone"
  ( TRY_N=2; ON_WORLDS=w40; if has "$LEVELS" 40; then LEVELS=40; else LEVELS=$(set -- $LEVELS; echo "$1"); fi
    facts "${FOLDER}_try" || exit 1
    one_model "${FOLDER}_try" "$FIRST"; grade "${FOLDER}_try" "$FIRST" "$FIRST"
    want=(); for w in $(worlds); do want+=("$w=$(conds_of "$w")"); done
    case "$THINK,$FIRST" in ,*) ;; *Qwen3-*) want+=("on:w40=$THINK");; esac
    report "${FOLDER}_try" --models "$(tag_of "$FIRST")" --try --want "${want[@]}" || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/more_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/more_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[more\] try" "$LOG_DIR/more_try.log" | tail -n 5
fi

step "what the KB says about the facts in each world"
facts "$FOLDER" || stop "the facts"
for m in $MODELS; do
  step "$(tag_of "$m")"
  one_model "$FOLDER" "$m"
  step "judge $(tag_of "$JUDGE"): the answers of $(tag_of "$m")"
  grade "$FOLDER" "$JUDGE" "$m"
  step "the tables so far"
  report "$FOLDER" --models $(names $MODELS) --brief || FAIL=1
done
stop_llm
step "REPORT"
report "$FOLDER" --models $(names $MODELS) --out "$FOLDER/report_more.md" || FAIL=1
echo "[more] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_more.md"
exit $FAIL
