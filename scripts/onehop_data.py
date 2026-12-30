"""Questions about one fact, for onehop.sh: PopQA and the Wikidata version of SimpleQuestions, next to the same KB. CPU, a minute.

python scripts/onehop_data.py --kg data/kg --passages data/corpus.wiki18.json --out .      -> data_popqa/, data_simpleq/
PopQA (Mallen et al., ACL 2023): 14,267 questions made from Wikidata facts with one template a relation. All of them are kept.
SimpleQuestions (Bordes et al., 2015): people wrote each question from one fact. Diefenbach et al. (ISWC 2017) mapped the facts to
Wikidata; of the test questions whose fact is in Wikidata, those are kept that name the fact's subject and ask for its object, and
whose two entities are in the KB: the file has ids and no names, so the names come from the KB. (Most of those that are left out
ask for a gender: "male" and "female" are not among the KB's entities.)

questions.jsonl, one line a question: s, o (id, title, label), relation, and "state": what the KB says as it is
  in     it states the fact
  other  it has the relation for the subject, with other objects only
  gap    it has the subject and nothing under the relation
  none   it does not have the subject
golds: the names the file gives; when the KB states the fact, also the other objects it has under the same relation (a singer
with two genres has two right answers). The passages are wiki-18 (as in Search-R1): corpus.own.json points to them.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.kg import KG  # noqa: E402
from gaps.text import key, strip_paren  # noqa: E402

RAW = "https://raw.githubusercontent.com/{}/{}/{}"
GIT = "https://github.com/{}.git"
FILES = {
    "popqa": ("AlexTMallen/adaptive-retrieval", "8172ab04794a1651488207c230286b0b3786d736", "data/popQA.tsv",
              "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"),
    "simpleq": ("askplatypus/wikidata-simplequestions", "df69267f1db4f85a71325e7e8c06e192bcaf0b0e",
                "annotated_wd_data_test_answerable.txt", "ed7e6ae299fa5cc170cc7b96411af6b66e2fbbfff068babee336474b7ce36666"),
}
# PopQA's 16 relations as properties of Wikidata
POPQA = {"occupation": 106, "place of birth": 19, "genre": 136, "father": 22, "country": 17, "producer": 162, "director": 57,
         "capital of": 1376, "screenwriter": 58, "composer": 86, "color": 462, "religion": 140, "sport": 641, "author": 50,
         "mother": 25, "capital": 36}


def by_web(repo, commit, path):
    with urllib.request.urlopen(RAW.format(repo, commit, path), timeout=60) as r:
        return r.read()


def by_git(repo, commit, path):
    """The same file by the road the code itself came: that one commit, and of its files only this one."""
    with tempfile.TemporaryDirectory() as d:
        git = lambda *x: subprocess.run(["git", "-C", d, *x], check=True, capture_output=True, timeout=300)
        git("init", "-q")
        git("remote", "add", "origin", GIT.format(repo))
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
        git("checkout", "-q", "FETCH_HEAD", "--", path)
        with open(os.path.join(d, path), "rb") as f:
            return f.read()


def fetch(name, folder):
    repo, commit, path, want = FILES[name]
    out = os.path.join(folder, f"{name}{os.path.splitext(path)[1]}")
    sha = lambda b: hashlib.sha256(b).hexdigest()
    if os.path.exists(out) and sha(open(out, "rb").read()) == want:
        return out
    for i in range(6):
        way = (by_web, by_git)[i % 2]
        try:
            got = way(repo, commit, path)
            if sha(got) != want:
                sys.exit(f"[onehop] {name}: the checksum of the downloaded file differs from the fixed one")
            os.makedirs(folder, exist_ok=True)
            with open(f"{out}.{os.getpid()}.part", "wb") as f:
                f.write(got)
            os.replace(f"{out}.{os.getpid()}.part", out)
            print(f"[onehop] {name}: downloaded ({len(got):,} bytes, {way.__name__})", flush=True)
            return out
        except (OSError, subprocess.SubprocessError) as e:
            why = (getattr(e, "stderr", None) or b"").decode("utf-8", "replace").strip()[-120:] or str(e)[:120]
            print(f"[onehop] {name}, {way.__name__}: {type(e).__name__}: {why}", flush=True)
            time.sleep(10 * i)
    sys.exit(f"[onehop] {name} could not be downloaded: {path} of {GIT.format(repo)} at {commit}")


def rows(name, path):
    """(id, subject id, its name or None, property, object id, its name or None, other names of the object, question)"""
    if name == "popqa":
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                qid = lambda k: r[k].rsplit("/", 1)[1]
                yield (r["id"], qid("s_uri"), r["s_wiki_title"] or r["subj"], r["subj"], POPQA[r["prop"]], qid("o_uri"), r["obj"],
                       json.loads(r["possible_answers"]), r["question"].strip())
        return
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            s, p, o, question = line.rstrip("\n").split("\t")
            if p[0] == "P":                              # R...: the question names the object and asks for the subject
                question = question.strip()
                yield str(i), s, None, None, int(p[1:]), o, None, [], question[:1].upper() + question[1:]


def build(name, path, kg):
    label = {p: r for p, r in kg.meta["relations"]}
    out, left = [], Counter()
    for i, s, s_title, s_label, p, o, o_label, other, question in rows(name, path):
        rs, ro = kg.row(s), kg.row(o)
        relation = label.get(p)
        if name == "simpleq" and (relation is None or rs < 0 or ro < 0):
            left["a relation the KB does not have" if relation is None else "an entity the KB does not have"] += 1
            continue
        s_title = kg.title(rs) if rs >= 0 else s_title
        o_title = kg.title(ro) if ro >= 0 else o_label
        s_label, o_label = s_label or strip_paren(s_title), o_label or strip_paren(o_title)
        there = kg.objects(rs, relation) if rs >= 0 and relation in kg.rel_code else []
        state = "none" if rs < 0 else "in" if ro >= 0 and relation in kg.rel_code and kg.has(rs, relation, ro) else \
            "other" if there else "gap"
        beside = [kg.title(x) for x in there if x != ro] if state == "in" else []
        golds = list(dict.fromkeys(g for t in [o_label, *other, o_title, *beside] for g in (t, strip_paren(t)) if g))
        also = list(dict.fromkeys(strip_paren(t) for t in beside if key(strip_paren(t)) != key(o_label)))[:6]
        out.append({"qid": f"{name}_{i}", "cat": "one", "split": "test", "question": question,
                    "answer": o_label + (f" (also right: {'; '.join(also)})" if also else ""), "golds": golds, "added": [],
                    "passages": [], "s": {"id": s, "title": s_title, "label": s_label},
                    "o": {"id": o, "title": o_title, "label": o_label}, "relation": relation or f"P{p}", "state": state})
    return out, left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True)
    ap.add_argument("--passages", required=True, help="the file that says where wiki-18 and its index are (run.sh with CORPORA=wiki18)")
    ap.add_argument("--out", default=".", help="where data_popqa and data_simpleq go")
    ap.add_argument("--sets", nargs="+", default=list(FILES), choices=list(FILES))
    a = ap.parse_args()
    kg = None
    for name in a.sets:
        d = os.path.join(a.out, f"data_{name}")
        os.makedirs(d, exist_ok=True)
        path = fetch(name, os.path.join(d, "raw"))
        if not os.path.exists(os.path.join(d, "kg")):
            os.symlink(os.path.abspath(a.kg), os.path.join(d, "kg"))
        with open(a.passages, encoding="utf-8") as f, open(os.path.join(d, f"corpus.{os.getpid()}.part"), "w", encoding="utf-8") as g:
            g.write(f.read())
        os.replace(os.path.join(d, f"corpus.{os.getpid()}.part"), os.path.join(d, "corpus.own.json"))
        final = os.path.join(d, "questions.jsonl")
        if not os.path.exists(final):
            kg = kg or KG(a.kg)
            qs, left = build(name, path, kg)
            with open(f"{final}.{os.getpid()}.part", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
            json.dump({"benchmark": name, "extends": [], "passages": "wiki-18 (E5), as in Search-R1", "left_out": dict(left)},
                      open(os.path.join(d, "data.json"), "w"))
            os.replace(f"{final}.{os.getpid()}.part", final)
        qs = [json.loads(x) for x in open(final, encoding="utf-8")]
        left = json.load(open(os.path.join(d, "data.json")))["left_out"]
        c, n = Counter(q["state"] for q in qs), len(qs)
        print(f"[onehop] {name}: {n:,} questions, {len({q['relation'] for q in qs})} relations. The KB as it is: states the fact "
              f"{100 * c['in'] / n:.1f} %, other objects only {100 * c['other'] / n:.1f} %, nothing under the relation {100 * c['gap'] / n:.1f} %, "
              f"no such subject {100 * c['none'] / n:.1f} %" + "".join(f"; left out: {v:,} with {k}" for k, v in left.items()), flush=True)


if __name__ == "__main__":
    main()
