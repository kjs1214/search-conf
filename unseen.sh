#!/usr/bin/env bash
# PART=1 MODELS=Qwen/Qwen3-32B bash unseen.sh   does the council raise the same agent on questions nobody has looked at? (README, E5 to E7)
#   PART=1  2WikiMultiHopQA, every type of question, 40 % of the KB's facts wrong    PART=2  the same questions, the KB as it is
#   PART=3  PopQA, SimpleQuestions and MuSiQue, 40 % wrong                           PART=4  the same questions, the KB as it is
#   PART="1 2"  both in one job ("3 4" as well, and "1 2 3 4": everything)
# The questions are number 301 to 1,000 of each set (the council was made with the first 300 in view) and all 552 of MuSiQue.
# The agents are 2b, where it is missing, 2dn, which has the council that corrects and fills no gap, and 2bx, which has none and is shown ten
# passages a find; each without thinking and with it: what E5 and E6 compare. And 2dx, without thinking: is it enough to delete (E7)?
# No two parts write the same file, so all of them may run at the same time, for both models, started some minutes apart. They go on in the
# folder of council2.sh, so wait until council2.sh is done with the model. Run a part again to continue it.
# SIDE=off      only the agents that do not think (E6), for the case that the first 300 questions leave only that open
# REPORT_ONLY=1 bash unseen.sh                  the tables and the readings of all that is there, both models (a CPU, a few minutes)
set -u
cd "$(dirname "$0")"
export MINE=2dn ALSO=2dx RIVALS="off:2b on:2b" THINK=2dn,2bx MORE=2bx ONLY_NEW=1 FIRST=${FIRST:-1000} SEEN=${SEEN:-300}
case ${SIDE:-both} in both) ;; off) RIVALS="off:2b" THINK=;; *) echo "[unseen] STOP: there is no side $SIDE (off, both)"; exit 1;; esac
if [ -n "${REPORT_ONLY:-}" ]; then
  export BENCHES="2wiki 2wiki_cmp popqa simpleq musique"
  exec bash council2.sh
fi
sets=; worlds=; n=0
for p in ${PART:-}; do
  case $p in 1|2) s="2wiki 2wiki_cmp";; 3|4) s="popqa simpleq musique";; *) echo "[unseen] STOP: there is no part $p (1, 2, 3, 4)"; exit 1;; esac
  case $p in 1|3) w=w40;; *) w=p00;; esac
  case " $sets " in *" $s "*) ;; *) sets="${sets:+$sets }$s";; esac
  case " $worlds " in *" $w "*) ;; *) worlds="${worlds:+$worlds }$w";; esac
  n=$((n + 1))
done
case "$n:$sets:$worlds" in
  0:*) echo "[unseen] STOP: say which part, for example PART=1 MODELS=Qwen/Qwen3-32B bash unseen.sh"; exit 1;;
  1:*|2:*" "*:"w40"|2:*" "*:"p00"|2:"2wiki 2wiki_cmp":*|2:"popqa simpleq musique":*|4:*) ;;
  *) echo "[unseen] STOP: these parts do not go into one job: $PART"; exit 1;;
esac
export BENCHES=$sets WORLDS=$worlds
echo "[unseen] part $PART: $BENCHES; $WORLDS; questions $((SEEN + 1)) to $FIRST$(case " $BENCHES " in *" musique "*) echo ", of MuSiQue all";; esac)"
exec bash council2.sh
