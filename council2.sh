#!/usr/bin/env bash
# bash council2.sh  the second council (2d): one rule for a fact the KB states wrongly and for one it does not have. Three witnesses as before
#                   (the KB, a reader of the passages, the model without a source). New: a gap is filled, a second look when the first passages do
#                   not say it, both sides heard when the passages name another object, the likelier object is shown instead of hiding the KB's,
#                   and where nobody can tell, the entry says so (gaps/council2.py).
#                   The agent is 2b, word for word, without thinking: it may say "unknown". Its opponents are 2b with thinking and without, and 2bg
#                   with thinking, which has to answer. Their answers are there from the jobs before; what is missing is made here.
#                   Next to it 2dx, which only takes out what is wrong, and 2dn, which puts the right object in its place and fills no gap: is it
#                   enough to delete? 2dg, which has to answer, too, and 2do, whose agent is shown only the KB's part, never a passage.
#                   2WikiMultiHopQA with every type of question (2wiki: the chains, 2wiki_cmp: the other types, as many as there are in the
#                   benchmark for the chains), PopQA and SimpleQuestions, the KB as it is and with 40 % of its facts wrong.
#                   It reads the folders of the jobs before and writes only its own (runs_council2), so it can run next to them. Needs
#                   65 GB of memory for the index of wiki-18. Run it again to continue.
# REST=1 bash council2.sh                     the same first, then 2d with thinking, the opponent with ten passages a find (2bx), 2d without each
#                                             of its parts, and the KB alone (2no)
# FIRST=1000 bash council2.sh                 1,000 questions of each set: the tables of the first 300 and, apart, those of the others
# REPORT_ONLY=1 bash council2.sh              the tables again
# NEEDED_ONLY=1 bash council2.sh              what the first council made of the facts the questions need (a CPU, two minutes)
# BENCHES=musique FIRST=552 bash council2.sh  a set nobody has looked at: the 552 questions of MuSiQue whose two facts are in the KB (scripts/musique_data.py)
# MODELS="Qwen/Qwen3-14B" BENCHES=popqa bash council2.sh     one model, one set. Two jobs with a model each may run at the same time, started some
#                                             minutes apart; then REPORT_ONLY=1 for the tables of both
# WORLDS=w40 bash council2.sh                 only with 40 % of the facts wrong (p00: only the KB as it is). Jobs of one model that share no set of passages
#                                             (2wiki and 2wiki_cmp search one, the others another) or no world write no file twice and may run at the same time
# ONLY_NEW=1 FIRST=1000 bash council2.sh      only the questions after the first 300: unseen.sh
# What is read from the tables was fixed before the first run: README, "The second council", E1 to E4.
set -uo pipefail
cd "$(dirname "$0")"
export MODELS=${MODELS:-"Qwen/Qwen3-14B Qwen/Qwen3-32B"}
source scripts/env.sh
source scripts/lib.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH
export LOG_DIR
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/council2_$(date +%m%d_%H%M).log") 2>&1
LEVEL=40; WORLDS=${WORLDS:-"w$LEVEL p00"}
BENCHES=${BENCHES:-"2wiki 2wiki_cmp popqa simpleq"}
FOLDER=${COUNCIL2_DIR:-$ROOT/runs_council2}
ONCE=${COUNCIL_DIR:-$ROOT/runs_council}                                                          # the first council: read, never written
DROP=${DROP_DIR:-$ROOT/runs_drop}; WHY=${WHY_DIR:-$ROOT/runs_why}; THINKS=${THINK_DIR:-$ROOT/runs_think}           # read, never written
ONE=${ONEHOP_DIR:-$ROOT/runs_onehop}; ONE_ON=${ONEHOP_THINK_DIR:-$ROOT/runs_onehop_think}
DROP_SEED=${DROP_SEED:-1}; WRONG_SEED=${WRONG_SEED:-1}
FIRST=${FIRST:-300}                   # of the 1,000 questions the other jobs sampled from each set, how many are run here
SEEN=${SEEN:-300}                     # the questions the first council was run on: what was changed since, was changed with them in view
[ "$BENCHES" = musique ] && SEEN=$FIRST    # nobody has looked at any of these: one table
ONLY_NEW=${ONLY_NEW:-}                # only the questions after the first $SEEN (of MuSiQue all of them), and only their tables
MINE=${MINE-2d}; ALSO=${ALSO-2dx,2dn,2dg,2do} # the method; only deleting; correcting without filling; the same that has to answer; an agent that is shown only the KB's part
RIVALS=${RIVALS-"off:2b on:2b on:2bg"}          # its opponents (off: without thinking, on: with). Made here only where the other jobs do not have them
if [ -n "${REST:-}" ]; then THINK=${THINK-2d,2bx}; MORE=${MORE-2df,2dh,2d1,2dk,2dq,2no}; else THINK=${THINK:-}; MORE=${MORE:-}; fi
AUDIT=${AUDIT:-600}                   # facts of the KB, picked at random, on which the witnesses are tested first
COUNCIL_WORKERS=${COUNCIL_WORKERS:-64}
RUNNER=${RUNNER:-scripts/council2_run.py}        # what runs the episodes; another world of the passages has a runner of its own, and a folder of its own
T0=$SECONDS; FAIL=0
step () { echo; echo "######## $1  ($(date '+%m-%d %H:%M'), $(( (SECONDS - T0) / 60 )) min)"; }
stop () { echo "[council2] STOP: $1"; exit 1; }
names () { local m; for m in "$@"; do tag_of "$m"; done; }
for b in $BENCHES; do case $b in 2wiki|2wiki_cmp|popqa|simpleq|musique) ;; *) stop "no set named $b (2wiki, 2wiki_cmp, popqa, simpleq, musique)";; esac; done
for r in $RIVALS; do case $r in off:2b|off:2bg|on:2b|on:2bg) ;; *) stop "no opponent named $r (off:2b, off:2bg, on:2b, on:2bg)";; esac; done
for w in $WORLDS; do case $w in w$LEVEL|p00) ;; *) stop "no world named $w (w$LEVEL, p00)";; esac; done
case "${THINK:+on:}$RIVALS" in *on:*) for m in $MODELS; do case "$m" in *Qwen3-*) ;; *) stop "$m has no thinking mode to switch: RIVALS=off:2b THINK= bash council2.sh";; esac; done;; esac
world () { case $1 in p00) echo "--drop 0 --drop-seed $DROP_SEED";; *) echo "--wrong $LEVEL --wrong-seed $WRONG_SEED";; esac; }
data_of () { case $1 in 2wiki) echo data;; 2wiki_cmp) echo data_types;; *) echo "data_$1";; esac; }
split_of () { case $1 in 2wiki*) echo "$SPLIT";; *) echo test;; esac; }
port_for () { case $1 in 2wiki*) echo 8100;; *) echo 8101;; esac; }
seen_of () { if [ "$1" = musique ]; then echo 0; else cut_to "$1" "$SEEN"; fi; }                            # nobody has looked at MuSiQue
new_only () { [ -n "$ONLY_NEW" ] && [ "$FIRST" -gt "$SEEN" ]; }
cut_to () { if [ "$1" = 2wiki_cmp ]; then echo $(( ($2 * 835 + 999) / 1000 )); else echo "$2"; fi; }     # set, questions: as many of the other types as the benchmark has for so many chains

agents () {       # folder, off or on (thinking), model, set, world, conditions, then options
  local corpus=wiki18 more=(--one-fact) no_closed=--no-closed
  case $4 in 2wiki*) corpus=own; more=();; musique) more=();; esac
  [ "$2" = on ] && more+=(--thinking)
  case "$4,$2,$5" in 2wiki_cmp,off,p00|musique,off,p00) no_closed=;; esac      # once: what the model answers without any source (the other sets have it)
  # shellcheck disable=SC2046
  "$PY" "$RUNNER" ${more[@]+"${more[@]}"} --council "$1/checks/$corpus/$5/$(tag_of "$3")" --audit "$AUDIT" \
    --data "$(data_of "$4")" --corpus own --retriever "http://localhost:$(port_for "$4")" --model "$3" --out "$1/$2/$4/$5/$(tag_of "$3")" \
    --base-url "http://localhost:$PORT/v1" --conds "$6" --n "$(cut_to "$4" 1000)" --first "$(cut_to "$4" "$FIRST")" --split "$(split_of "$4")" --seed "$SEED" \
    --topk "$TOPK" --budget "$BUDGET" --workers "$COUNCIL_WORKERS" --flat $no_closed $(world "$5") "${@:7}"
}
judge () {        # folder, judge, model, set, then options
  local d=() x w; for x in off on; do for w in $WORLDS; do d+=("$1/$x/$4/$w/$(tag_of "$3")"); done; done
  "$PY" scripts/judge.py "${d[@]}" --data "$(data_of "$4")" --model "$2" --base-url "http://localhost:$PORT/v1" --workers "$WORKERS" "${@:5}"
}
report () {       # folder, then options
  local b sets=() facts=(); for b in $BENCHES; do
    case $b in
      2wiki) sets+=("$b=data:$SPLIT:$DROP/2wiki,$WHY/2wiki_think,$THINKS/on,$THINKS/off,$ONCE/off/$b,$ONCE/on/$b,$1/off/$b,$1/on/$b"); facts+=("$b=$DROP/2wiki/facts_wrong.json");;
      2wiki_cmp) sets+=("$b=data_types:$SPLIT:$1/off/$b,$1/on/$b");;
      musique) sets+=("$b=data_musique:test:$1/off/$b,$1/on/$b"); facts+=("$b=$1/musique/facts_wrong.json");;
      *) sets+=("$b=data_$b:test:$ONE/$b,$ONE_ON/$b,$ONCE/off/$b,$ONCE/on/$b,$1/off/$b,$1/on/$b"); facts+=("$b=$ONE/$b/facts_onehop.json");;
    esac
  done
  "$PY" scripts/council2_report.py --set "${sets[@]}" --facts ${facts[@]+"${facts[@]}"} --seed "$SEED" --first-council "$ONCE/checks" --checks "$1/checks" --kg data/kg \
    --wrong-seed "$WRONG_SEED" "${@:2}"
}
tables () {       # all of them, and at the end once more what decides
  local out=$1/report_council2.md seen=$FIRST; [ "$FIRST" -gt "$SEEN" ] && seen=$SEEN
  # shellcheck disable=SC2046,SC2086
  new_only || report "$1" --mine "$1" --models $(names $MODELS) --first "$seen" --out "$out" || return 1
  if [ "$FIRST" -gt "$SEEN" ]; then
    echo; echo "==== THE QUESTIONS NOBODY HAS LOOKED AT ===="
    # shellcheck disable=SC2046,SC2086
    report "$1" --models $(names $MODELS) --first "$FIRST" --skip "$SEEN" --out "$1/report_council2_rest.md" || return 1
    out=$1/report_council2_rest.md
  fi
  echo; echo "==== THE SECOND COUNCIL AND THE STRONG OPPONENT ===="
  sed -n '/^# Every agent/,/^# The readings/p' "$out" | sed -n '/^Right, unknown/,/^2Wiki.*the score by the type/p' | sed '$d'
  sed -n '/^# The readings/,/^What each part is for\|^# 2Wiki\|^# PopQA\|^# SimpleQ\|^# What/p' "$out" | sed '$d'
}
if [ -n "${NEEDED_ONLY:-}" ]; then
  # shellcheck disable=SC2046,SC2086
  report "$FOLDER" --models $(names $MODELS) --first "$SEEN" --needed; exit
fi
if [ -n "${REPORT_ONLY:-}" ]; then tables "$FOLDER"; exit; fi
"$PY" scripts/council2_run.py --check || stop "the texts and the settling are not what they should be"

UP=
trap 'stop_llm; for p in $UP; do pkill -f "scripts/retriever_server.py .*--port $p" 2>/dev/null; done' EXIT
step "the KB, the passages and their searches (the index of wiki-18 takes minutes to load)"
for p in 8100 8101; do curl -sf "http://localhost:$p/health" >/dev/null 2>&1 || UP="$UP $p"; done
corpora=; case " $BENCHES " in *" 2wiki"*) corpora=own;; esac
case " $BENCHES " in *" popqa "*|*" simpleq "*|*" musique "*) corpora="$corpora wiki18";; esac
BENCH=2wiki CORPORA=$corpora PREPARE_ONLY=1 KEEP_SEARCH=1 bash run.sh > "$LOG_DIR/council2_data.log" 2>&1 \
  || { tail -n 40 "$LOG_DIR/council2_data.log"; stop "the data or a search (above: the last lines of its log)"; }
grep -E "^\[(search|run)\]" "$LOG_DIR/council2_data.log" | tail -n 5
case " $BENCHES " in *" 2wiki_cmp "*)
  { "$PY" scripts/get_data.py --out data/raw --sets 2wiki_dev && "$PY" scripts/build_all.py --bench 2wiki --data data --out data_all \
    && "$PY" scripts/build_types.py --all data_all --out data_types; } || stop "the other types of question of 2WikiMultiHopQA";; esac
case " $BENCHES " in *" musique "*)
  which_are_wrong () { "$PY" scripts/wrong_facts.py --data data_musique --levels "$LEVEL" --seed "$WRONG_SEED" --drop-seed "$DROP_SEED" --split test --n 1000 \
      --sample-seed "$SEED" --out "$1/musique/facts_wrong.json"; }
  { "$PY" scripts/musique_data.py --kg data/kg --passages data/corpus.wiki18.json --out data_musique && which_are_wrong "$FOLDER" \
    && which_are_wrong "${FOLDER}_try"; } || stop "the questions of MuSiQue";; esac
one=; for b in $BENCHES; do case $b in popqa|simpleq) one="$one $b";; esac; done
# shellcheck disable=SC2086
[ -z "$one" ] || "$PY" scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --sets $one || stop "the questions"

sets=(); for b in $BENCHES; do sets+=("$b=$(data_of "$b"):$(split_of "$b"):http://localhost:$(port_for "$b")"); done
"$PY" scripts/council2_blind.py --set "${sets[@]}" --seed "$SEED" || stop "something but the question reaches the model"

one_model () {    # folder, off or on, model, conditions, and "missing" when only those are to be made that no job has made yet
  local f=$1 x=$2 m=$3 c=$4 b w t skip; t=$(tag_of "$m")
  for b in $BENCHES; do
    skip=()
    if new_only; then skip=(--skip "$(seen_of "$b")"); fi
    if [ -n "${5:-}" ]; then
      if [ "$FIRST" -gt "$SEEN" ] && [ -z "$ONLY_NEW" ] && report "$f" --models "$t" --first "$SEEN" --has "$b" "$t" "$c" "$x"; then skip=(--skip "$(seen_of "$b")"); fi     # those are there
      if report "$f" --models "$t" --first "$FIRST" ${skip[@]+--skip "$SEEN"} --has "$b" "$t" "$c" "$x"; then
        echo "[council2] $b: the answers of $c, thinking $x, for $t are there already"; continue
      fi
      echo "[council2] $b: not all answers of $c, thinking $x, for $t are there yet, so they are made here${skip[*]:+ without the first $SEEN}"
    fi
    for w in $WORLDS; do
      if agents "$f" "$x" "$m" "$b" "$w" "$c" ${skip[@]+"${skip[@]}"} --is-complete; then echo "[council2] $b, $w, thinking $x, $c: complete"; continue; fi
      serve "$m" || { echo "[council2] $t: FAILED (server)"; FAIL=1; return 1; }
      echo "[council2] $t, $b, $w, thinking $x, $c  ($(( (SECONDS - T0) / 60 )) min)"
      agents "$f" "$x" "$m" "$b" "$w" "$c" ${skip[@]+"${skip[@]}"} || agents "$f" "$x" "$m" "$b" "$w" "$c" ${skip[@]+"${skip[@]}"} \
        || { echo "[council2] $t, $b, $w, thinking $x: FAILED"; FAIL=1; }
    done
  done
}
grade () {        # folder, judge, model
  local b w at=()
  for b in $BENCHES; do for w in $WORLDS; do case $b in 2wiki*) at+=("own/$w");; *) at+=("wiki18/$w");; esac; done; done
  for b in $BENCHES; do
    judge "$1" "$2" "$3" "$b" --is-complete && { echo "[judge] $b: complete"; continue; }
    serve "$2" || { echo "[judge] FAILED (server)"; FAIL=1; return; }
    judge "$1" "$2" "$3" "$b" || judge "$1" "$2" "$3" "$b" || FAIL=1
  done
  if llm_ready && [ "$CUR" = "$2" ]; then      # for the tables: names the council put in, held against the true ones
    "$PY" scripts/council2_report.py --models "$(tag_of "$3")" --checks "$1/checks" --kg data/kg --wrong-seed "$WRONG_SEED" --same "http://localhost:$PORT/v1" "$2" --at "${at[@]}" || FAIL=1
  fi
}
called () { case $1 in "$MINE"|"$MINE,"*) echo "THE SECOND COUNCIL ($1)";; *) echo "$1";; esac; }
stage () {        # "off:conditions" or "on:conditions", "+" before those of which only what is missing is made; then models: each model, its judge, the tables so far
  local m part x c only
  for m in "${@:2}"; do
    for part in $1; do
      only=; case $part in +*) only=missing; part=${part#+};; esac
      x=${part%%:*}; c=${part#*:}
      step "$(tag_of "$m"), thinking $x: $(called "$c")${only:+, the opponent, where it is missing}, $(if new_only; then echo "questions $((SEEN + 1)) to"; else echo "the first"; fi) $FIRST$(new_only || echo " questions") of each set"
      one_model "$FOLDER" "$x" "$m" "$c" $only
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
    for c in $MINE ${ALSO//,/ } ${MORE//,/ }; do want+=("$c:off"); done; for c in ${THINK//,/ }; do want+=("$c:on"); done
    for r in $RIVALS; do want+=("${r#*:}:${r%%:*}"); done
    one_model "$f" off "$one" "$MINE${ALSO:+,$ALSO}${MORE:+,$MORE}"
    for r in $RIVALS; do one_model "$f" "${r%%:*}" "$one" "${r#*:}" missing; done
    [ -z "$THINK" ] || one_model "$f" on "$one" "$THINK"
    grade "$f" "$one" "$one"
    # shellcheck disable=SC2086
    report "$f" --models "$(tag_of "$one")" --first 2 --try --want "${want[@]}" --worlds $WORLDS || FAIL=1
    stop_llm; exit $FAIL ) > "$LOG_DIR/council2_try.log" 2>&1 \
    || { tail -n 60 "$LOG_DIR/council2_try.log"; stop "the small try failed (above: the last lines of its log)"; }
  grep -E "^\[council\] try" "$LOG_DIR/council2_try.log" | tail -n 5
fi

# first the method and its opponents, model by model: that decides. Then the rest, if it was asked for, beginning with the model that is still up
back=; for m in $MODELS; do back="$m $back"; done
rivals=; for r in $RIVALS; do rivals="$rivals +$r"; done
# shellcheck disable=SC2086
stage "off:$MINE${ALSO:+,$ALSO}$rivals" $MODELS
# shellcheck disable=SC2086
[ -z "$THINK$MORE" ] || stage "${THINK:+on:$THINK} ${MORE:+off:$MORE}" $back
stop_llm
step "REPORT"
tables "$FOLDER" || FAIL=1
echo "[council2] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL   report: $FOLDER/report_council2.md"
exit $FAIL
