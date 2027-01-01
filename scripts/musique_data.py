"""The questions of MuSiQue whose facts are in the KB, for council2.sh (BENCHES=musique): a second set of questions that need two facts, next to
2WikiMultiHopQA. CPU, a minute, and a download of 270 MB the first time.

python scripts/musique_data.py --kg data/kg --passages data/corpus.wiki18.json --out data_musique

MuSiQue-Ans (Trivedi et al., TACL 2022) is made of questions about one fact; people wrote the question that puts them together. Many of the single
facts come from Wikidata and are written as "Steve Hillage >> spouse", so a question whose two facts both look like this says which facts it needs.
Kept is every such question, of the training and of the development set (nothing is trained here), for which the KB as it is states both facts and
the object of the first is the subject of the second, the same entity and not only the same name. Questions of three facts are left out: 40 are.

questions.jsonl   a record as those of scripts/build_data.py: x, d, y (id, title, label), relations, state "in" twice. golds: the answer, its other names
                  in MuSiQue, and the names of the KB's other objects under the same relation. passages: none is given for a fact (the whole of
                  Wikipedia is searched), so -1 stands there
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.council import alike  # noqa: E402
from gaps.kg import KG  # noqa: E402
from gaps.text import strip_paren  # noqa: E402

VERSION = 1
REPO, REV = "bdsaglam/musique", "22873a405dd809893b22ada0b499299fb612d2df"
FILES = {"musique_ans_v1.0_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
         "musique_ans_v1.0_train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(folder):
    os.makedirs(folder, exist_ok=True)
    for name, want in FILES.items():
        path = os.path.join(folder, name)
        if not (os.path.exists(path) and sha(path) == want):
            from huggingface_hub import hf_hub_download
            print(f"[musique] {name}: downloading", flush=True)
            hf_hub_download(REPO, name, repo_type="dataset", revision=REV, local_dir=folder)
            if sha(path) != want:
                sys.exit(f"[musique] {name}: checksum differs from the fixed one")
        yield path


def two_facts(q):
    """((subject, relation, object) of the first fact, (relation, object) of the second) when both are written as facts."""
    steps = q["question_decomposition"]
    if len(steps) != 2 or not all(" >> " in s["question"] for s in steps):
        return None
    (x, r1), (ref, r2) = (tuple(p.strip() for p in s["question"].split(" >> ", 1)) for s in steps)
    return ((x, r1, steps[0]["answer"]), (r2, steps[1]["answer"])) if ref == "#1" and "#" not in x else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True)
    ap.add_argument("--passages", required=True, help="the file that says where wiki-18 and its index are")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    os.makedirs(a.out, exist_ok=True)
    if not os.path.lexists(out("kg")):
        os.symlink(os.path.realpath(a.kg), out("kg"))
    part = out(f"part.{os.getpid()}")
    with open(a.passages, encoding="utf-8") as f, open(part, "w", encoding="utf-8") as g:
        g.write(f.read())
    os.replace(part, out("corpus.own.json"))
    info = json.load(open(out("data.json"))) if os.path.exists(out("data.json")) else {}
    if os.path.exists(out("questions.jsonl")) and (info.get("version"), info.get("sha")) == (VERSION, sha(out("questions.jsonl"))):
        print(f"[musique] {a.out} is ready: {info['questions']:,} questions")
        return
    kg, rows, n = KG(a.kg), [], Counter()

    def named(name):                                                 # the entities the KB has under this name
        how, found = kg.find(name)
        return [int(r) for r in found] if how == "exact" else []

    for path in fetch(out("raw")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                n["questions"] += 1
                facts = two_facts(q)
                if not facts:
                    continue
                (x, r1, d), (r2, y) = facts
                n["two written facts"] += 1
                if r1 not in kg.rel_code or r2 not in kg.rel_code:
                    continue
                fits = lambda row, v: alike(kg.title(row), v) or row in named(v)
                chains = [(s, m, e) for s in named(x) for m in kg.objects(s, r1) if fits(m, d) for e in kg.objects(m, r2) if fits(e, y)]
                if not chains:
                    continue
                s, m, e = (int(v) for v in chains[0])
                beside = [kg.title(o) for o in kg.objects(m, r2) if o != e]
                golds = list(dict.fromkeys(g for t in [q["answer"], y, *(q.get("answer_aliases") or []), kg.title(e), *beside] for g in (t, strip_paren(t)) if g))
                ent = lambda row, label: {"id": kg.id(row), "title": kg.title(row), "label": label}
                rows.append({"qid": q["id"], "type": "two facts", "question": q["question"].strip(), "answer": q["answer"], "golds": golds, "split": "test", "cat": "NP",
                             "state": ["in", "in"], "x": ent(s, x), "d": ent(m, d), "y": ent(e, y), "relations": [r1, r2], "passages": [-1, -1], "added": [],
                             "from": "dev" if "_dev" in os.path.basename(path) else "train"})
    if len({r["qid"] for r in rows}) != len(rows) or len(rows) < 500:
        sys.exit(f"[musique] {len(rows)} questions, {len({r['qid'] for r in rows})} different ones: not what was expected")
    rows.sort(key=lambda r: r["qid"])
    with open(part, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    meta = {"version": VERSION, "benchmark": "musique", "sha": sha(part), "extends": [], "questions": len(rows), "from": dict(Counter(r["from"] for r in rows)),
            "seen": dict(n), "relations": Counter(r for q in rows for r in q["relations"]).most_common()}
    os.replace(part, out("questions.jsonl"))
    with open(part, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(part, out("data.json"))
    print(f"[musique] {len(rows):,} questions -> {a.out} ({meta['from']}); of {n['questions']:,} questions {n['two written facts']:,} have two written facts")


if __name__ == "__main__":
    main()
