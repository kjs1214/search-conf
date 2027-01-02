"""About 100 of the judge's verdicts for a person to check, because the judge is of the same family as the agents (a CPU, minutes; nothing is changed).

python scripts/judge_sample.py [--runs runs_council2] [--n 104] [--seed 0]
Picks, with a fixed seed, answers that the judge was asked about: as many from each set, half of them accepted and half rejected, one a question. They are
printed in random order WITHOUT the verdict; the verdicts are in the last line, in base64, so that nobody reads them by accident. How often the judge
says yes in all is printed for each set: the agreement on all its verdicts is the one on the accepted and the one on the rejected, weighed by it.
"""
import argparse
import base64
import glob
import json
import os
import random
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from gaps.io import read_jsonl  # noqa: E402

DATA = {"2wiki": "data", "2wiki_cmp": "data_types", "popqa": "data_popqa", "simpleq": "data_simpleq", "musique": "data_musique"}
GROUP = {"2wiki": "2WikiMultiHopQA", "2wiki_cmp": "2WikiMultiHopQA", "popqa": "PopQA", "simpleq": "SimpleQuestions", "musique": "MuSiQue"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs_council2"))
    ap.add_argument("--n", type=int, default=104)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool = {}                                                          # (set, verdict) -> [(folder of the run, set folder, qid, condition)]
    for path in sorted(glob.glob(os.path.join(a.runs, "o[nf]*", "*", "*", "*", "judge.jsonl"))):
        bench = path.split(os.sep)[-4]
        if bench in DATA:
            for r in read_jsonl(path):
                pool.setdefault((GROUP[bench], bool(r["yes"])), []).append((os.path.dirname(path), bench, r["qid"], r["cond"]))
    groups = sorted({g for g, _ in pool})
    if not groups:
        sys.exit(f"[sample] STOP: no verdicts under {a.runs}")
    for g in groups:
        yes, no = len(pool.get((g, True), ())), len(pool.get((g, False), ()))
        print(f"[sample] {g}: the judge was asked {yes + no:,} times and said yes {yes:,} times ({100 * yes / (yes + no):.1f} %)")
    rng, each, chosen, used = random.Random(a.seed), max(1, round(a.n / (2 * len(groups)))), [], set()
    for g in groups:
        for verdict in (True, False):
            some, k = sorted(pool.get((g, verdict), ())), 0
            rng.shuffle(some)
            for x in some:
                if k < each and x[2] not in used:
                    used.add(x[2])
                    chosen.append((*x, g, verdict))
                    k += 1
    rng.shuffle(chosen)
    want, said, questions = {}, {}, {}
    for d, bench, qid, cond, *_ in chosen:
        want.setdefault(d, set()).add((qid, cond))
        questions.setdefault(bench, set()).add(qid)
    for d, keys in want.items():
        for name in ("episodes.jsonl", "closed.jsonl"):
            path = os.path.join(d, name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:                    # the records are long: only those that are wanted are read whole
                for line in f:
                    if not any(q in line[:200] for q, _ in keys):
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if (r["qid"], r["cond"]) in keys:
                        said[d, r["qid"], r["cond"]] = r["prediction"]
    asked = {(b, r["qid"]): r for b, ids in questions.items() for r in read_jsonl(os.path.join(ROOT, DATA[b], "questions.jsonl")) if r["qid"] in ids}
    chosen = [x for x in chosen if (x[0], x[2], x[3]) in said and (x[1], x[2]) in asked]
    print(f"\n[sample] {len(chosen)} answers. For each: does the answer name the same thing as the reference? The same in another form (a fuller or shorter name,\n"
          "another spelling, a full date for a year, a country for its adjective) is yes; something else, a second candidate beside it, or no answer is no.\n")
    for i, (d, bench, qid, cond, g, _) in enumerate(chosen, 1):
        q = asked[bench, qid]
        names = [x for x in dict.fromkeys(q["golds"]) if x != q["answer"]][:6]
        print(json.dumps({"no": i, "set": g, "question": q["question"], "reference": q["answer"], "other names": names, "answer": said[d, qid, cond]}, ensure_ascii=False))
    key = "".join("y" if v else "n" for *_, v in chosen)
    print("\n[sample] the judge's verdicts, in the same order, not to be read before the check is done: " + base64.b64encode(key.encode()).decode())


if __name__ == "__main__":
    main()
