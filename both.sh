#!/usr/bin/env bash
# MODELS=Qwen/Qwen3-14B bash both.sh    the council when the passages are wrong, too: 40 % of the KB's facts are stated wrongly on the page of their
#                   subject, wherever it names them (gaps/misstated.py), by errors that have nothing to do with the KB's own. "The KB as it is" is then
#                   the world in which only the passages are wrong, "40 % wrong" the one in which both are. Does a council that hears the passages
#                   spoil a KB that is right? What is read was fixed before the first run: README, E8.
# The first 300 questions of each set of council2.sh, the same agents: 2b, 2dn (the council corrects) and 2dx (it only takes out) without thinking, then 2b and
# 2dn with it. Everything is made here, in a folder of its own (runs_both): no answer from a world with the right passages is read. Run it again to continue.
# BENCHES="popqa simpleq" bash both.sh  some of the sets. Two jobs of one model may run at the same time when one has 2wiki and 2wiki_cmp, the other popqa and
#                   simpleq, each with a LOG_DIR of its own, started some minutes apart. Jobs of different models may always run at the same time
# THINK= bash both.sh                   only the agents that do not think: what E8 reads
# TEXT_WRONG=20 BOTH_DIR=$PWD/runs_both20 bash both.sh       another share of wrong passages, in another folder
# REPORT_ONLY=1 bash both.sh            the tables again, of both models
set -u
cd "$(dirname "$0")"
export TEXT_WRONG=${TEXT_WRONG:-40} TEXT_SEED=${TEXT_SEED:-2}
none=$PWD/runs_both_reads_no_other_folder
export RUNNER=scripts/both_run.py COUNCIL2_DIR=${BOTH_DIR:-$PWD/runs_both}
export DROP_DIR=$none WHY_DIR=$none THINK_DIR=$none ONEHOP_DIR=$none ONEHOP_THINK_DIR=$none COUNCIL_DIR=$none
export MINE=2dn ALSO=2dx RIVALS="off:2b" THINK=${THINK-2b,2dn} MORE=
grep -q '"$RUNNER"' council2.sh || { echo "[both] STOP: this council2.sh has no place for another runner (it needs version 9.4)"; exit 1; }
if [ -z "${REPORT_ONLY:-}" ]; then
  ( source scripts/env.sh; "$PY" scripts/both_run.py --check ) || { echo "[both] STOP: the passages are not changed as they should be"; exit 1; }
  echo "[both] $TEXT_WRONG % of the KB's facts are stated wrongly by the passages; in the tables \"the KB as it is\" means that only the passages are wrong, \"40 % wrong\" that both are"
fi
exec bash council2.sh
