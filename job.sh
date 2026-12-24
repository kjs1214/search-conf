#!/usr/bin/env bash
# bash job.sh     the control condition (s0b) and two published methods, both benchmarks, own paragraphs. Run it again to
#                 continue what is missing. Order: a small try of everything; the control; and only if the KB is worth having
#                 at all (scripts/summary.py --gate), the methods. The tables of everything come last.
# METHODS=cog,cogf bash job.sh     without ToG-2
set -uo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
unset DATA_DIR RUNS_DIR KB_DIR CORPORA CONDS N RETRIEVER_PORT BENCH          # each part below sets its own
export LOG_DIR
METHODS=${METHODS:-cog,cogf,tog2,tog2f}       # the short ones last
ALL=s0,s0b,2,2r,2f,2b,2bf
T0=$SECONDS
part () { echo; echo "################ $1  ($(( (SECONDS - T0) / 60 )) min)"; }
names () { local m; for m in $MODELS; do basename "$m" | tr '[:upper:]' '[:lower:]'; done; }
some () {        # some LOG command...: everything goes to the log file, only the lines that tell how far it is to the screen
  local log=$1; shift
  "$@" 2>&1 | tee -a "$log" | grep --line-buffered -E \
    "^\[(run|judge)\] .*(done in|FAILED|asked|min,|STOP)|^\[hosts\]|^\[llm\] (ready|start FAILED|not ready|retrying)|^######## "
  return "${PIPESTATUS[0]}"
}
summary () { "$PY" scripts/summary.py --bench hotpot=data_hotpot:runs_hotpot 2wiki=data:runs --models $(names) "$@"; }

if [ -z "${NO_TRY:-}" ]; then
  part "1. a small try: 8 questions, one model, every condition and both methods"
  FIRST=${TRY_MODEL:-Qwen/Qwen3-14B}
  ( export BENCH=hotpot N=2 MODELS=$FIRST JUDGE=$FIRST RUNS_DIR=$PWD/runs_hotpot_try5 CONDS=s0,s0b,2b,2bf,2f,2,2r KEEP_SEARCH=1
    some "$LOG_DIR/try5.log" bash run.sh && HOSTS=$METHODS some "$LOG_DIR/try5.log" bash run.sh ) \
    || { echo "[job] STOP: the small try failed. The last lines of its log:"; tail -n 60 "$LOG_DIR/try5.log"; exit 1; }
  "$PY" scripts/summary.py --bench hotpot=data_hotpot:runs_hotpot_try5 --models "$(basename "$FIRST" | tr '[:upper:]' '[:lower:]')" \
    --try --methods "$METHODS" || { echo "[job] STOP: a method does not run as it should"; exit 1; }
fi

part "2. the control condition"
FAIL=0
BENCH=hotpot CONDS=$ALL some "$LOG_DIR/control_hotpot.log" bash run.sh || FAIL=1
BENCH=2wiki CORPORA=own CONDS=$ALL some "$LOG_DIR/control_2wiki.log" bash run.sh || FAIL=1
if [ "$FAIL" = 1 ]; then
  echo "[job] STOP: a part of the control failed. The last lines of the logs:"
  tail -n 40 "$LOG_DIR/control_hotpot.log" "$LOG_DIR/control_2wiki.log"; exit 1
fi
summary --out summary.md
summary --gate || exit $?

part "3. the published methods: hotpot"
BENCH=hotpot HOSTS=$METHODS bash run.sh || FAIL=1
"$PY" scripts/summary.py --bench hotpot=data_hotpot:runs_hotpot --models $(names)
part "4. the published methods: 2wiki"
BENCH=2wiki CORPORA=own HOSTS=$METHODS bash run.sh || FAIL=1

part "5. everything"
summary --out summary.md
echo "[job] $(( (SECONDS - T0) / 60 )) min, failed: $FAIL"
exit $FAIL
