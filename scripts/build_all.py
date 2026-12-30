"""Every question of a benchmark's development set, for runs that need no written facts (drop.sh with BENCHES=2wiki_all or
hotpot_all). CPU, a minute. Reads --data, the folder scripts/build_data.py or scripts/build_hotpot.py made, and writes into
--out:

questions.jsonl  2WikiMultiHopQA: all 12,576 questions of its development set, of all four types. The chain questions
                 (compositional, inference) are the records of --data, unchanged. A question of the other two types
                 (comparison, bridge_comparison) gets a record without written facts.
                 HotpotQA: all 7,405 questions of its development set, each a record without written facts
data.json        the counts
kg, corpus.own.json   the KB and the passages of --data: one search server serves both folders

A record without written facts: qid, type, group, question, answer, golds, split, cat "-", state [], passages (the paragraphs
the benchmark gives for the question, as ids in the corpus of --data), added []. The agents need no more than that.
group  the type; for the two comparison types of 2WikiMultiHopQA also what the facts to compare are: "dates" (Wikidata5M has
       no dates, so deleting facts from the KB cannot touch these questions), "entities", or both
split  dev (40%) or test, by the same hash of the question's id as in --data
"""
import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter

import ijson

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from build_data import DATES, clean, sha, split_of  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402

VERSION = 1
EXPECTED = {"2wiki": {"questions": 12576, "compositional": 5236, "inference": 1549, "comparison": 3040, "bridge_comparison": 2751},
            "hotpot": {"questions": 7405}}


def titles(data):
    with open(os.path.join(data, "corpus.jsonl"), encoding="utf-8") as f:
        return {json.loads(line)["title"]: i for i, line in enumerate(f)}


def bare(qid, kind, group, question, answer, articles, pid):
    return {"qid": qid, "type": kind, "group": group, "question": question, "answer": answer, "golds": [answer],
            "split": split_of(qid), "cat": "-", "state": [], "passages": [pid[t] for t in articles if t in pid], "added": []}


def twowiki(data, pid):
    chain = {q["qid"]: q for q in read_jsonl(os.path.join(data, "questions.jsonl"))}
    with open(os.path.join(data, "raw", "dev.json"), "rb") as f:
        for d in ijson.items(f, "item"):
            if d["_id"] in chain:
                yield chain[d["_id"]], 2
                continue
            dates = [clean(e[1]) in DATES for e in d["evidences"]]
            what = "dates" if all(dates) else "entities and dates" if any(dates) else "entities"
            articles = list(dict.fromkeys(t for t, _ in d["supporting_facts"]))
            yield bare(d["_id"], d["type"], f"{d['type']}, {what}", d["question"], clean(d["answer"]), articles, pid), len(articles)


def hotpot(data, pid):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(data, "raw", "**", "validation-*.parquet"), recursive=True))
    if len(files) != 1:
        raise SystemExit(f"[all] {data}/raw: expected the one file of HotpotQA's development set, found {len(files)}")
    for batch in pq.ParquetFile(files[0]).iter_batches(batch_size=1000, columns=["id", "question", "answer", "type", "supporting_facts"]):
        for d in batch.to_pylist():
            articles = list(dict.fromkeys(d["supporting_facts"]["title"]))
            yield bare(d["id"], d["type"], d["type"], clean(d["question"]), clean(d["answer"]), articles, pid), len(articles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["2wiki", "hotpot"])
    ap.add_argument("--data", required=True, help="the benchmark's folder with its chain questions, passages and KB")
    ap.add_argument("--out", required=True)
    ap.add_argument("--any-counts", action="store_true", help="do not compare the counts with the expected ones (tests)")
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    os.makedirs(a.out, exist_ok=True)
    if not os.path.lexists(out("kg")):
        os.symlink(os.path.realpath(os.path.join(a.data, "kg")), out("kg"))
    shutil.copyfile(os.path.join(a.data, "corpus.own.json"), out("corpus.own.json"))          # the same passages and index
    base = sha(os.path.join(a.data, "questions.jsonl"))
    info = json.load(open(out("data.json"))) if os.path.exists(out("data.json")) else {}
    if os.path.exists(out("questions.jsonl")) and (info.get("version"), info.get("from"), info.get("sha")) == \
            (VERSION, base, sha(out("questions.jsonl"))):
        print(f"[all] {a.out} is ready: {info['questions']:,} questions")
        return
    pid = titles(a.data)
    made = sorted({"2wiki": twowiki, "hotpot": hotpot}[a.bench](a.data, pid), key=lambda x: x[0]["qid"])
    rows = [r for r, _ in made]
    short = sum(len(r["passages"]) < n for r, n in made)
    part = out(f"questions.jsonl.{os.getpid()}.part")    # its own name: several jobs may come here at the same time
    with open(part, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    n = {"version": VERSION, "benchmark": a.bench + "_all", "from": base, "sha": sha(part), "extends": [],
         "questions": len(rows), "with written facts": sum("x" in r for r in rows), "type": dict(Counter(r["type"] for r in rows)),
         "group": dict(Counter(r.get("group", r["type"]) for r in rows)),
         "split": dict(Counter(r["split"] for r in rows)), "a paragraph of the question is not in the passages": short}
    got = {"questions": len(rows), **{t: n["type"].get(t, 0) for t in EXPECTED[a.bench] if t != "questions"}}
    if got != EXPECTED[a.bench] and not a.any_counts:
        sys.exit(f"[all] the counts are not the expected ones: another file than the benchmark's development set?\n  {got}\n  {EXPECTED[a.bench]}")
    if len({r["qid"] for r in rows}) != len(rows):
        sys.exit("[all] a question is there twice")
    os.replace(part, out("questions.jsonl"))
    with open(part, "w", encoding="utf-8") as f:
        json.dump(n, f, ensure_ascii=False)
    os.replace(part, out("data.json"))
    print(f"[all] {len(rows):,} questions -> {a.out}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(n["group"].items()))
          + f"; {n['split'].get('dev', 0):,} of them in the development half"
          + (f"; {short} with a paragraph that is not among the passages" if short else ""))


if __name__ == "__main__":
    main()
