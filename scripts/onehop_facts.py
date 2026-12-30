"""What the KB says about each question's one fact when 40 % of its facts are deleted or stated wrongly (onehop.sh). CPU, a minute.

python scripts/onehop_facts.py --data data_popqa --n 1000 --out runs_onehop/popqa/facts_onehop.json
One letter per world, for the questions whose fact the KB states as it is (the others have "" everywhere):
  1  a right object is there and no wrong one beside it        b  a right object and a wrong one
  x  a wrong object in the place of every right one            0  neither
Right objects: the reference, and the others the KB has under the relation as it is. The wrong objects are those the entry names
under the relation now and did not name before (for a father, a mother, a child, a spouse or a sibling also somebody who names the
subject from the other side). The worlds are those of drop.sh (p40) and wrong.sh (w40): the same facts of the same KB.
"other": what the KB as it is has under the relation where it does not have the reference (nobody made these wrong).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=40)
    ap.add_argument("--wrong-seed", type=int, default=1)
    ap.add_argument("--drop-seed", type=int, default=1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sample-seed", type=int, default=1)
    a = ap.parse_args()
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"kind": "onehop", "level": a.level, "wrong_seed": a.wrong_seed, "drop_seed": a.drop_seed, "split": a.split, "n": a.n,
           "sample_seed": a.sample_seed, "questions": sha}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if {k: old.get(k) for k in cfg} == cfg:
            print(f"[facts] {a.out} is ready")
            return table(a.data, old)
        if {**{k: old.get(k) for k in cfg}, "n": a.n} != cfg or old["n"] > a.n:
            sys.exit(f"[facts] {a.out} was made with other settings; use another folder")
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.sample_seed, flat=True)
    kg0 = KG(os.path.join(a.data, "kg"))
    worlds = {f"p{a.level}": Thin(kg0, a.level / 100, a.drop_seed), f"w{a.level}": Wrong(kg0, a.level / 100, a.wrong_seed)}
    out = dict(cfg, worlds=list(worlds), has={}, wrong={}, other={}, state={q["qid"]: q["state"] for q in qs})
    for q in qs:
        out["has"][q["qid"]] = dict.fromkeys(worlds, "")
        if q["state"] == "other":                    # the KB as it is names somebody else than the reference
            out["other"][q["qid"]] = [kg0.title(e) for e in kg0.objects(kg0.row(q["s"]["id"]), q["relation"])]
        if q["state"] != "in":
            continue
        s, r, o = kg0.row(q["s"]["id"]), q["relation"], kg0.row(q["o"]["id"])
        if not kg0.has(s, r, o):
            sys.exit(f"[facts] {q['qid']}: the KB does not state the fact, as the question file says it does: another KB?")
        right, before = {o, *kg0.objects(s, r)}, named(kg0, s, r)
        for w, kg in worlds.items():
            new = sorted(named(kg, s, r) - before)
            there = any(kg.has(s, r, g) for g in right)
            out["has"][q["qid"]][w] = ("b" if there else "x") if new else ("1" if there else "0")
            if new:
                out["wrong"][q["qid"]] = [kg.title(e) for e in new]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = f"{a.out}.{os.getpid()}.part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(part, a.out)
    table(a.data, out)


def table(name, f):
    known = [h for q, h in f["has"].items() if f["state"][q] == "in"]
    print(f"[facts] {os.path.basename(os.path.normpath(name))}: {len(f['has']):,} questions, the KB states the fact of {len(known):,}. Of these (%):")
    for w in f["worlds"]:
        c = Counter(h[w] for h in known)
        print(f"[facts]   {'deleted' if w[0] == 'p' else 'wrong  '} {w[1:]} %: " + ", ".join(
            f"{k} {100 * c[k] / max(len(known), 1):.1f}" for k in "1bx0") + "   (1 right, b right and wrong, x wrong only, 0 gone)")


if __name__ == "__main__":
    main()
