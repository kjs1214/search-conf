"""Which of each question's two facts the KB still has when a share of its facts is deleted (drop.sh). CPU, a minute.

python scripts/drop_facts.py --data data --levels 0,20,40,60 --n 1000 --out runs_drop/2wiki/facts.json
A fact counts the way the question file counts it. 2WikiMultiHopQA: the triple, from either side for family relations.
HotpotQA: the value can be seen in the entity's entry (scripts/build_hotpot.py). A fact the KB never had stays missing.
Writes {"levels": [...], "has": {qid: ["11", "10", ...]}, ...}: per level, for the first and the second fact, 1 when the KB
has it. The questions are those drop.sh runs: the first --n of the split, whatever their category. A question without written
facts (scripts/build_all.py: every type of question) gets "" at every level: what the KB has for it is not known.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from build_hotpot import shown  # noqa: E402
from gaps.io import read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Thin  # noqa: E402
from gaps.text import strip_paren  # noqa: E402


def has(kg, q) -> str:
    if "x" not in q:                                     # no written facts
        return ""
    row = lambda i: kg.row(i) if i else -1
    x, d, (s1, s2), (r1, r2) = row(q["x"]["id"]), row(q["d"]["id"]), q["state"], q["relations"]
    if "kb" in q:                                        # HotpotQA: what the entry shows
        one = s1 == "in" and shown(kg, x, strip_paren(q["d"]["title"]), d)[0] == "in"
        two = s2 == "in" and shown(kg, d, q["answer"])[0] == "in"
    else:
        one = s1 == "in" and kg.has(x, r1, d)
        two = s2 == "in" and kg.has(d, r2, row(q["y"]["id"]))
    return f"{int(one)}{int(two)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="0,20,40,60", help="%% of the KB's facts that are deleted")
    ap.add_argument("--seed", type=int, default=1, help="of the deletion")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sample-seed", type=int, default=1)
    a = ap.parse_args()
    levels = sorted({int(x) for x in a.levels.split(",")})
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"levels": levels, "seed": a.seed, "split": a.split, "n": a.n, "sample_seed": a.sample_seed, "questions": sha}
    name = json.load(open(os.path.join(a.data, "data.json"))).get("benchmark", "2wiki")
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if {k: old.get(k) for k in cfg} == cfg:
            print(f"[facts] {a.out} is ready")
            return table(name, old)
        fixed = [k for k in cfg if k not in ("levels", "n")]          # more levels or more questions: made again
        if [old.get(k) for k in fixed] != [cfg[k] for k in fixed] or old.get("n", 0) > a.n:
            sys.exit(f"[facts] {a.out} was made with other settings; use another DROP_DIR\n  there "
                     f"{ {k: old.get(k) for k in cfg} }\n  here  {cfg}")
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.sample_seed, flat=True)
    kg = KG(os.path.join(a.data, "kg"))
    out = dict(cfg, facts=len(kg.fact_rel), deleted={}, has={q["qid"]: [] for q in qs})
    for level in levels:
        thin = Thin(kg, level / 100, a.seed) if level else kg
        out["deleted"][str(level)] = thin.deleted if level else 0
        for q in qs:
            out["has"][q["qid"]].append(has(thin, q))
    wrong = [q["qid"] for q in qs if has(kg, q) != "".join(str(int(s == "in")) for s in q["state"])]
    if wrong:
        sys.exit(f"[facts] {len(wrong)} questions whose facts the KB does not have as the question file says (first: {wrong[0]}): "
                 "another KB than the one the questions were made with?")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = f"{a.out}.{os.getpid()}.part"                 # its own name: several jobs may come here at the same time
    with open(part, "w") as f:
        json.dump(out, f)
    os.replace(part, a.out)
    table(name, out)


def table(name, f):
    known = [h for h in f["has"].values() if h[0]]
    n, rest = len(known), len(f["has"]) - len(known)
    print(f"[facts] {name}: {len(f['has']):,} questions of {f['split']}" + (f", {rest:,} of them without written facts" if rest else "")
          + (f". Of the two facts a question needs, the KB has (% of the {n:,} questions with written facts):" if rest and n else
             ". Of the two facts a question needs, the KB has (% of the questions):" if n else "."))
    if not n:
        print("[facts]   facts deleted: " + ", ".join(f"{level} %: {f['deleted'][str(level)]:,}" for level in f["levels"]))
        return
    print("[facts]   deleted   both    one   none   facts deleted")
    for i, level in enumerate(f["levels"]):
        c = Counter(h[i].count("1") for h in known)
        print(f"[facts]   {level:>5} %  {100 * c[2] / n:5.1f}  {100 * c[1] / n:5.1f}  {100 * c[0] / n:5.1f}   {f['deleted'][str(level)]:>12,}")


if __name__ == "__main__":
    main()
