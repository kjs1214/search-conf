"""The second benchmark: HotpotQA questions with the two facts people wrote down for them. CPU, a few minutes. Writes into
--out the files scripts/build_data.py writes for 2WikiMultiHopQA (corpus.jsonl, questions.jsonl, data.json):

corpus.jsonl     every paragraph of HotpotQA (contexts of train and dev), one per title, sorted by title
questions.jsonl  the questions of resources/hotpot_chains.json.gz (scripts/make_hotpot.py: X --r1--> D --r2--> answer)

The facts are people's words, not Wikidata's, so there is no relation to look for. What the KB has is decided by what its
tool shows, without anyone's judgement: of the entry of X, whether D can be seen in it; of the entry of D, the answer.
  in       D itself, or every word of the value in the facts of one relation
  missing  not a single word of the value anywhere in the entry
Questions with anything between the two (KB: "Maine", value: "Yarmouth, Maine") are left out, and so are the few where a
number or a date seems to be there. Which relation shows the value does not matter: a fact that only looks present counts
as present, which can make what the gaps cost look smaller, not larger.
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from build_data import CAT, clean, looked_up, replace_if_new, sha, split_of  # noqa: E402
from gaps.kg import KG  # noqa: E402
from gaps.text import key, loose, strip_paren  # noqa: E402

EXPECTED = {"passages": 507494, "NP": 48, "NA": 150, "NB": 143, "NN": 383}
VERSION = 1
SMALL = set("the a an of in and to on at for with by from s".split())


def questions(folder, text=None):
    """All questions of HotpotQA (distractor setting: train and dev). text: a dict that gets every paragraph by its title."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(folder, "**", "*.parquet"), recursive=True))
    if len(files) != 3:
        raise SystemExit(f"[data] {folder}: expected the 3 files of HotpotQA, found {len(files)}")
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000):
            for d in batch.to_pylist():
                if text is not None:
                    for t, sents in zip(d["context"]["title"], d["context"]["sentences"]):
                        p = clean(" ".join(s.strip() for s in sents))
                        if len(p) > len(text.get(t, "")):
                            text[t] = p
                yield {"id": d["id"], "question": d["question"], "answer": d["answer"], "type": d["type"],
                       "articles": list(dict.fromkeys(d["supporting_facts"]["title"]))}


def words(s):
    return {w for w in loose(s).split() if w not in SMALL}


def shown(kg, row, value, other=-1):
    """("in", the relation that shows it), ("out", None) or ("unclear", None): is the value in the KB entry of the row?
    other: the row of the value, when it is an entity of the KB."""
    if row < 0:
        return "out", None
    want, by, seen, me = words(value), defaultdict(set), set(), kg.title(row)
    for s, r, o in kg.facts(row):
        end = o if s == me else s                         # a family fact stated from the other side names it first
        if other >= 0 and end == kg.title(other):
            return "in", r
        w = words(end)
        by[r] |= w
        seen |= w
    full = [r for r in by if want and want <= by[r]]
    return ("in", full[0]) if full else ("unclear", None) if want & seen else ("out", None)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--hotpot", "--chains", "--kg", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--any-counts", action="store_true", help="do not compare the counts with the expected ones (tests)")
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    info = json.load(open(out("data.json"))) if os.path.exists(out("data.json")) else {}
    if os.path.exists(out("corpus.jsonl")) and os.path.exists(out("questions.jsonl")) and \
            (info.get("version"), info.get("sha")) == (VERSION, sha(out("questions.jsonl"))):
        print(f"[data] {a.out} is ready")
        return
    with gzip.open(a.chains, "rt", encoding="utf-8") as f:
        chains = {c["qid"]: c for c in json.load(f)["chains"]}
    text, asked = {}, {}
    for q in questions(a.hotpot, text):
        if q["id"] in chains:
            asked[q["id"]] = q
    titles = sorted(text)
    pid = {t: i for i, t in enumerate(titles)}
    with open(out("corpus.jsonl.part"), "w", encoding="utf-8") as f:
        for i, t in enumerate(titles):
            f.write(json.dumps({"id": i, "title": t, "text": text[t]}, ensure_ascii=False) + "\n")

    kg, rows, unclear = KG(a.kg), [], 0
    for qid in sorted(chains):
        c, q = chains[qid], asked[qid]
        (xq, x_title, x_label), (dq, d_title, d_label, *also), (r1, r2) = c["x"], c["d"], c["relations"]
        x, b, answer = kg.row(xq), kg.row(dq), clean(q["answer"])
        literal = bool(re.search(r"\d", answer))
        (s1, k1), (s2, k2) = shown(kg, x, strip_paren(d_title), b), shown(kg, b, answer)
        if "unclear" in (s1, s2) or (literal and s2 == "in"):
            unclear += 1
            continue
        if s1 != "in":
            back = x >= 0 and b >= 0 and bool((kg.fact_obj[kg.fact_off[b]:kg.fact_off[b + 1]] == x).any())
            s1 = "no subject" if x < 0 else "no object" if b < 0 else "only from the other side" if back else "empty"
        if s2 != "in":
            known = kg.named("n", key(answer)) or kg.named("l", loose(answer))
            s2 = "no subject" if b < 0 else "number or date" if literal else "empty" if known else "no object"
        st = [s1, s2]
        show = lambda row, other: kg.title(row) if row >= 0 else other
        facts = [dict(id=xq, row=x, title=show(x, x_title), names=[x_title, x_label], relation=r1, object=show(b, d_title)),
                 dict(id=dq, row=b, title=show(b, d_title), names=[d_title, d_label, strip_paren(d_title), *also],
                      relation=r2, object=answer)]
        rows.append({
            "qid": qid, "type": "bridge", "question": clean(q["question"]), "answer": answer, "golds": [answer],
            "split": split_of(qid), "cat": CAT[(s1 == "in", s2 == "in")], "state": st,
            "x": {"id": xq, "title": x_title, "label": x_label, "name_leads_to": looked_up(kg, x_title, x)},
            "d": {"id": dq, "title": d_title, "label": d_label, **({"also": also[0]} if also else {})},
            "y": {"id": None, "label": answer},
            "relations": [r1, r2], "kb": [k1, k2], "passages": [pid[x_title], pid[d_title]],
            "added": [f for f, s in zip(facts, st) if s != "in"]})
    with open(out("questions.jsonl.part"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    cat = Counter(r["cat"] for r in rows)
    n = {"version": VERSION, "benchmark": "hotpot", "sha": sha(out("questions.jsonl.part")), "extends": [],
         "passages": len(titles), "questions": len(rows), "left out, unclear": unclear, "cat": dict(cat),
         "split": {s: dict(Counter(r["cat"] for r in rows if r["split"] == s)) for s in ("dev", "test")},
         "state1": dict(Counter(r["state"][0] for r in rows)), "state2": dict(Counter(r["state"][1] for r in rows)),
         "name_leads_to": dict(Counter(r["x"]["name_leads_to"] for r in rows))}
    print("[data] " + json.dumps(n))
    got = {"passages": len(titles), **cat}
    if not a.any_counts and got != EXPECTED:
        raise SystemExit(f"[data] STOP: these counts are not the expected ones {EXPECTED}; an input differs")
    with open(out("data.json.part"), "w") as f:
        json.dump(n, f, indent=1)
    replace_if_new(out("corpus.jsonl.part"), out("corpus.jsonl"))
    os.replace(out("data.json.part"), out("data.json"))         # before the questions: "ready" needs both to agree
    os.replace(out("questions.jsonl.part"), out("questions.jsonl"))
    print(f"[data] {len(titles):,} passages and {len(rows):,} questions -> {a.out}")


if __name__ == "__main__":
    main()
