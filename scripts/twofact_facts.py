"""What the KB says about the two facts of each question of MuSiQue when a share of its facts is deleted or stated wrongly (more.sh).
CPU, a minute.

python scripts/twofact_facts.py --data data_musique --levels 20,40,60 --out runs_more/musique/facts.json
Two letters, one a fact, in each of the worlds p20, p40, ... (deleted) and w20, w40, ... (stated wrongly), with the meaning they
have in scripts/onehop_facts.py:
  1  a right object is there and no wrong one beside it        b  a right object and a wrong one
  x  a wrong object in the place of every right one            0  neither
Right objects: of the first fact the entity the question goes on from; of the second every object the KB as it is has under the
relation (a film with nine actors has nine right answers, and golds of the question file holds them all). The wrong objects are
those the entry names under the relation now and did not name before, for a family relation from either side.
w[qid][world]["1"]: the wrong bridges (ids, titles) and the answers the KB of that world gives when one goes on from them;
w[qid][world]["2"]: the wrong answers (ids, titles). The worlds are those of drop.sh, wrong.sh and onehop.sh: the same facts.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from gaps.io import read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Thin, Wrong  # noqa: E402
from wrong_facts import named  # noqa: E402


def steps(kg0, q):
    """(subject, relation, right objects, what the entry names as it is) of each fact, rows of the KB."""
    x, d, y = (kg0.row(q[k]["id"]) for k in "xdy")
    r1, r2 = q["relations"]
    return (x, r1, {d}, named(kg0, x, r1)), (d, r2, {y, *kg0.objects(d, r2)}, named(kg0, d, r2))


def says(kg, facts):
    """(the two letters, what is wrong) in the world of kg."""
    letters, wrong = "", {}
    for i, (s, r, right, before) in enumerate(facts, 1):
        new, there = sorted(named(kg, s, r) - before), any(kg.has(s, r, o) for o in right)
        letters += ("b" if there else "x") if new else ("1" if there else "0")
        if new:
            wrong[str(i)] = {"ids": [kg.id(e) for e in new], "titles": [kg.title(e) for e in new]}
            if i == 1:
                wrong["1"]["answers"] = sorted({kg.title(o) for e in new for o in named(kg, e, facts[1][1])})
    return letters, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="20,40,60")
    ap.add_argument("--wrong-seed", type=int, default=1)
    ap.add_argument("--drop-seed", type=int, default=1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sample-seed", type=int, default=1)
    a = ap.parse_args()
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"kind": "twofact", "levels": sorted({int(x) for x in a.levels.split(",")}), "wrong_seed": a.wrong_seed, "drop_seed": a.drop_seed,
           "split": a.split, "n": a.n, "sample_seed": a.sample_seed, "questions": sha}
    if os.path.exists(a.out):
        old = json.load(open(a.out, encoding="utf-8"))
        if {k: old.get(k) for k in cfg} == cfg:
            print(f"[facts] {a.out} is ready")
            return table(old)
        fixed = [k for k in cfg if k not in ("levels", "n")]          # more levels or more questions: made again
        if [old.get(k) for k in fixed] != [cfg[k] for k in fixed] or old.get("n", 0) > a.n:
            sys.exit(f"[facts] {a.out} was made with other settings; use another folder")
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.sample_seed, flat=True)
    kg0 = KG(os.path.join(a.data, "kg"))
    facts = {q["qid"]: steps(kg0, q) for q in qs}
    lost = [q for q, f in facts.items() if says(kg0, f) != ("11", {})]
    if lost:
        sys.exit(f"[facts] {len(lost)} questions whose two facts the KB does not state (first: {lost[0]}): another KB?")
    out = dict(cfg, has={q: {} for q in facts}, w={})
    for level in cfg["levels"]:
        for world, kg in ((f"p{level:02d}", Thin(kg0, level / 100, a.drop_seed)), (f"w{level:02d}", Wrong(kg0, level / 100, a.wrong_seed))):
            for q, f in facts.items():
                out["has"][q][world], wrong = says(kg, f)
                if wrong:
                    out["w"].setdefault(q, {})[world] = wrong
            del kg
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = f"{a.out}.{os.getpid()}.part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(part, a.out)
    table(out)


def table(f):
    n = len(f["has"])
    print(f"[facts] {n:,} questions, the KB as it is states both facts of each. What is left (% of the questions):")
    for world in next(iter(f["has"].values())):
        c = Counter("x" if "x" in h[world] else "0" if "0" in h[world] else "b" if "b" in h[world] else "1" for h in f["has"].values())
        print(f"[facts]   {'deleted' if world[0] == 'p' else 'wrong  '} {world[1:]} %: " + ", ".join(
            f"{what} {100 * c[k] / n:.1f}" for k, what in (("1", "both facts right"), ("b", "right, a wrong value beside one"), ("x", "only a wrong value for one or both"),
                                                           ("0", "one or both gone")) if c[k]))


if __name__ == "__main__":
    main()
