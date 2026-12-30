"""What the KB says about each question's two facts when a share of its facts is stated wrongly (wrong.sh). CPU, a minute.

python scripts/wrong_facts.py --data data --levels 0,20,40,60 --n 1000 --out runs_drop/2wiki/facts_wrong.json
Per level and fact one letter:
  1  the KB states the fact (a family fact: from either side) and no wrong value beside it
  x  the KB states a wrong value in its place
  b  both: the fact, and a wrong value under the same relation
  0  neither: the KB never had the fact, or its only statement now is a fact about somebody else
2WikiMultiHopQA goes by the triples. A wrong value of the fact (X, r, D) is an object the entry of X has under r at this level
and did not have before (for a family relation also somebody who is now named as X's parent, child, spouse or sibling from
the other side). HotpotQA goes by what the entry shows (scripts/build_hotpot.py): 1 when it still shows the value, x when
it did and does not any more, 0 when it never did; there is no b and no list of wrong values there. A question without
written facts (scripts/build_all.py) gets "" at every level.
Writes {"levels": [...], "has": {qid: ["11", "1x", ...]}, "w": {qid: {level: {"1": {...}, "2": {...}}}}, ...}. For a wrong
first fact: the wrong bridges (ids, titles) and the answers the KB of that level gives when one goes on from them. For a
wrong second fact: the wrong answers (ids, titles).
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
from gaps.kg import FAMILY, KG, Wrong  # noqa: E402
from gaps.text import strip_paren  # noqa: E402


def named(kg, s, relation):
    """The rows the entry of s names under the relation: its objects, and for a family relation the subjects that state the
    counterpart with s as their object ("D | child | X" names D in the entry of X)."""
    out = set(kg.objects(s, relation)) if relation in kg.rel_code else set()
    a, b = int(kg.back_off[s]), int(kg.back_off[s + 1])
    for r in FAMILY.get(relation, ()):
        out |= {int(x) for x in kg.back_sub[a:b][kg.back_rel[a:b] == kg.rel_code[r]]}
    return out


def one(kg0, kg, s, r, o):
    """(letter, rows of the wrong values) for the fact (s, r, o), which the KB has at level 0."""
    new = sorted(named(kg, s, r) - named(kg0, s, r))
    there = kg.has(s, r, o)
    return ("b" if there else "x") if new else ("1" if there else "0"), new


def has(kg0, kg, q):
    """(the two letters, the wrong values) of a question at the level of kg."""
    if "x" not in q:                                     # no written facts
        return "", {}
    row = lambda i: kg0.row(i) if i else -1
    x, d, (s1, s2), (r1, r2) = row(q["x"]["id"]), row(q["d"]["id"]), q["state"], q["relations"]
    if "kb" in q:                                        # HotpotQA: what the entry shows
        a0 = s1 == "in" and shown(kg0, x, strip_paren(q["d"]["title"]), d)[0] == "in"
        b0 = s2 == "in" and shown(kg0, d, q["answer"])[0] == "in"
        a = a0 and shown(kg, x, strip_paren(q["d"]["title"]), d)[0] == "in"
        b = b0 and shown(kg, d, q["answer"])[0] == "in"
        return ("1" if a else "x" if a0 else "0") + ("1" if b else "x" if b0 else "0"), {}
    y, letters, w = row(q["y"]["id"]), "", {}
    for i, (state, s, r, o) in enumerate(((s1, x, r1, d), (s2, d, r2, y)), 1):
        if state != "in" or not kg0.has(s, r, o):
            letters += "0"
            continue
        letter, new = one(kg0, kg, s, r, o)
        letters += letter
        if new:
            w[str(i)] = {"ids": [kg.id(e) for e in new], "titles": [kg.title(e) for e in new]}
            if i == 1:                                   # where the wrong bridges lead: the answers of the KB at this level
                w["1"]["answers"] = sorted({kg.title(e2) for e in new for e2 in named(kg, e, r2)})
    return letters, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="0,20,40,60", help="%% of the KB's facts that are stated wrongly")
    ap.add_argument("--seed", type=int, default=1, help="of the wrong facts")
    ap.add_argument("--drop-seed", type=int, default=1, help="the seed drop.sh was run with: level 0 is its folder p00")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sample-seed", type=int, default=1)
    a = ap.parse_args()
    levels = sorted({0, *(int(x) for x in a.levels.split(","))})
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"kind": "wrong", "levels": levels, "seed": a.seed, "drop_seed": a.drop_seed, "split": a.split, "n": a.n,
           "sample_seed": a.sample_seed, "questions": sha}
    name = json.load(open(os.path.join(a.data, "data.json"))).get("benchmark", "2wiki")
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if {k: old.get(k) for k in cfg} == cfg:
            print(f"[facts] {a.out} is ready")
            return table(name, old)
        fixed = [k for k in cfg if k not in ("levels", "n")]          # more levels or more questions: made again
        if [old.get(k) for k in fixed] != [cfg[k] for k in fixed] or old.get("n", 0) > a.n:
            sys.exit(f"[facts] {a.out} was made with other settings; use another folder\n  there "
                     f"{ {k: old.get(k) for k in cfg} }\n  here  {cfg}")
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.sample_seed, flat=True)
    kg0 = KG(os.path.join(a.data, "kg"))
    out = dict(cfg, facts=len(kg0.fact_rel), wrong={}, has={q["qid"]: [] for q in qs}, w={})
    for level in levels:
        kg = Wrong(kg0, level / 100, a.seed) if level else kg0
        out["wrong"][str(level)] = kg.wrong if level else 0
        for q in qs:
            letters, w = has(kg0, kg, q)
            out["has"][q["qid"]].append(letters)
            if w:
                out["w"].setdefault(q["qid"], {})[str(level)] = w
    bad = [q["qid"] for q in qs if "x" in q and out["has"][q["qid"]][0] != "".join(str(int(s == "in")) for s in q["state"])]
    if bad:
        sys.exit(f"[facts] {len(bad)} questions whose facts the KB does not have as the question file says (first: {bad[0]}): "
                 "another KB than the one the questions were made with?")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = f"{a.out}.{os.getpid()}.part"                 # its own name: several jobs may come here at the same time
    with open(part, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(part, a.out)
    table(name, out)


def table(name, f):
    known = [h for h in f["has"].values() if h[0]]
    n, rest = len(known), len(f["has"]) - len(known)
    print(f"[facts] {name}: {len(f['has']):,} questions of {f['split']}" + (f", {rest:,} of them without written facts" if rest else "") + ".")
    if not n:
        print("[facts]   facts stated wrongly: " + ", ".join(f"{level} %: {f['wrong'][str(level)]:,}" for level in f["levels"]))
        return
    print(f"[facts]   Of the two facts a question needs (% of the {n:,} questions with written facts): right = stated and nothing "
          "wrong beside it; wrong = a wrong value in its place, or beside it")
    print("[facts]    wrong   both right   one wrong   both wrong   a fact with the right and a wrong value   facts stated wrongly")
    for i, level in enumerate(f["levels"]):
        c = Counter(sum(x in "xb" for x in h[i]) for h in known)
        clean = sum(h[i] == "11" for h in known)
        both = sum("b" in h[i] for h in known)
        print(f"[facts]   {level:>5} %   {100 * clean / n:9.1f}   {100 * c[1] / n:9.1f}   {100 * c[2] / n:10.1f}   {100 * both / n:38.1f}   "
              f"{f['wrong'][str(level)]:>12,}")


if __name__ == "__main__":
    main()
