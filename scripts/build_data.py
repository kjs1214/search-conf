"""The passages and the questions. CPU, about 2 minutes. Writes into --out:

corpus.jsonl     every paragraph of 2WikiMultiHopQA (contexts of train, dev and test), one per title, sorted by title;
                 a passage's id is its line number
questions.jsonl  all dev questions that ask for a chain of two facts, X --r1--> D --r2--> answer: the types "compositional"
                 and "inference". None of them is left out.
data.json        the counts printed at the end, and which earlier question files this one contains unchanged ("extends":
                 records made with those stay usable)

What the KB has for a question is read off the Wikidata ids, never off names:
  cat    NP both facts are in the KB, NA the first is missing, NB the second, NN both
  state  per fact: in the KB, or why not: "date" (Wikidata5M has no dates), "no subject" / "no object" (that entity
         is not in it), "other value" (the slot holds something else), "other relation" (the two are linked, by
         another relation), "empty"
  added  the missing facts as KB facts, for the filled-KB condition
  split  dev (40%) for development, test for the final numbers; decided by a hash of the question's id
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter

import ijson

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.kg import KG  # noqa: E402
from gaps.text import strip_paren  # noqa: E402

DATES = {"date of birth", "date of death", "publication date", "inception"}
CAT = {(True, True): "NP", (False, True): "NA", (True, False): "NB", (False, False): "NN"}
EXPECTED = {"passages": 398354, "NP": 4023, "NA": 879, "NB": 1382, "NN": 501}
VERSION = 2


def clean(s):
    return re.sub(r"\s+", " ", s).strip()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()[:16]


def replace_if_new(part, path):
    """The same bytes are not written again: the search index and its server belong to the file that is there."""
    if os.path.exists(path) and sha(path) == sha(part):
        os.remove(part)
    else:
        os.replace(part, path)


def split_of(qid):
    return "dev" if int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16) % 10 < 4 else "test"


def state(kg, s, r, o, sid, oid):
    """s, o: rows (-1: not in the KB). oid None: the value is a date."""
    if oid is None or r in DATES:
        return "date"
    if s < 0 or o < 0:
        return "no subject" if s < 0 else "no object"
    if kg.has(s, r, o):
        return "in"
    if kg.objects(s, r):
        return "other value"
    a, b = int(kg.fact_off[s]), int(kg.fact_off[s + 1])
    return "other relation" if (kg.fact_obj[a:b] == o).any() else "empty"


def looked_up(kg, name, row):
    """What the question's own name for X leads to."""
    how, rows = kg.find(name)
    if how == "none":
        return "none"
    if row in rows:
        return "right" if how == "exact" and len(rows) == 1 else "listed"
    return "wrong" if how == "exact" else "near"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--train", "--dev", "--test", "--ids", "--kg", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--any-counts", action="store_true", help="do not compare the counts with the expected ones (tests)")
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    info = json.load(open(out("data.json"))) if os.path.exists(out("data.json")) else {}
    before = sha(out("questions.jsonl")) if os.path.exists(out("questions.jsonl")) else None
    if before and os.path.exists(out("corpus.jsonl")) and (info.get("version"), info.get("sha")) == (VERSION, before):
        print(f"[data] {a.out} is ready")
        return
    text, chain = {}, []
    with gzip.open(a.ids, "rt", encoding="utf-8") as f:
        known = json.load(f)
    for path in (a.train, a.dev, a.test):
        with open(path, "rb") as f:
            for d in ijson.items(f, "item"):
                for t, sents in d["context"]:
                    p = clean(" ".join(s.strip() for s in sents))
                    if len(p) > len(text.get(t, "")):
                        text[t] = p
                if path == a.dev and d["_id"] in known["ids"]:
                    chain.append(d)
    titles = sorted(text)
    pid = {t: i for i, t in enumerate(titles)}
    with open(out("corpus.jsonl.part"), "w", encoding="utf-8") as f:
        for i, t in enumerate(titles):
            f.write(json.dumps({"id": i, "title": t, "text": text[t]}, ensure_ascii=False) + "\n")

    kg, rows = KG(a.kg), []
    for d in sorted(chain, key=lambda d: d["_id"]):
        (x_label, r1, d_label), (d_again, r2, y_label) = [[clean(v) for v in e] for e in d["evidences"]]
        also = [d_again] if d_again != d_label else []          # the second fact writes the same entity differently
        x_title, d_title = dict.fromkeys(t for t, _ in d["supporting_facts"])
        xq, dq, yq = known["ids"][d["_id"]]
        x, b, y = kg.row(xq), kg.row(dq), kg.row(yq) if yq else -1
        st = [state(kg, x, r1, b, xq, dq), state(kg, b, r2, y, dq, yq)]
        show = lambda row, other: kg.title(row) if row >= 0 else other
        facts = [dict(id=xq, row=x, title=show(x, x_title), names=[x_title, x_label], relation=r1, object=show(b, d_title)),
                 dict(id=dq, row=b, title=show(b, d_title), names=[d_title, d_label, strip_paren(d_title), *also],
                      relation=r2, object=show(y, y_label))]
        rows.append({
            "qid": d["_id"], "type": d["type"], "question": d["question"], "answer": clean(d["answer"]),
            "golds": list(dict.fromkeys([clean(d["answer"]), *known["names"].get(yq, [])])),
            "split": split_of(d["_id"]), "cat": CAT[(st[0] == "in", st[1] == "in")], "state": st,
            "x": {"id": xq, "title": x_title, "label": x_label, "name_leads_to": looked_up(kg, x_title, x)},
            "d": {"id": dq, "title": d_title, "label": d_label, **({"also": also[0]} if also else {})},
            "y": {"id": yq, "label": y_label},
            "relations": [r1, r2], "passages": [pid[x_title], pid[d_title]],
            "added": [f for f, s in zip(facts, st) if s != "in"]})
    lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in rows]
    with open(out("questions.jsonl.part"), "w", encoding="utf-8") as f:
        f.writelines(lines)
    this, extends = sha(out("questions.jsonl.part")), []
    if before:                                      # an earlier file is there: is every one of its questions unchanged?
        with open(out("questions.jsonl"), encoding="utf-8") as f:
            old = f.readlines()
        same = set(old) <= set(lines)
        if same:
            extends = [h for h in dict.fromkeys([before, *info.get("extends", [])]) if h != this]
        print(f"[data] the {len(old):,} questions that were here are " + ("unchanged" if same else "NOT all the same now"))

    cat = Counter(r["cat"] for r in rows)
    n = {"version": VERSION, "sha": this, "extends": extends, "passages": len(titles), "questions": len(rows),
         "cat": dict(cat),
         "split": {s: dict(Counter(r["cat"] for r in rows if r["split"] == s)) for s in ("dev", "test")},
         "state1": dict(Counter(r["state"][0] for r in rows)), "state2": dict(Counter(r["state"][1] for r in rows)),
         "name_leads_to": dict(Counter(r["x"]["name_leads_to"] for r in rows)),
         "type": {t: dict(Counter(r["cat"] for r in rows if r["type"] == t)) for t in ("compositional", "inference")}}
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
