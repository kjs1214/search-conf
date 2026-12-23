"""How easy is the search? For the questions of one split: is the passage that states a fact among the first k, when the
query is the question itself, or the name of the fact ("<X> director", "<D> place of birth")? No model involved."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--retriever", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("[search] " + open(a.out).read())
        return
    s = RemoteDenseSearch(JsonlCorpus(os.path.join(a.data, "corpus.jsonl")), a.retriever)
    qs = [q for q in read_jsonl(os.path.join(a.data, "questions.jsonl")) if q["split"] == a.split]

    def one(q):
        r1, r2 = q["relations"]
        top = lambda t: {d["id"] for d in s.search(t, k=a.topk)}
        p1, p2 = q["passages"]
        whole = top(q["question"])
        return [p1 in whole, p2 in whole, p1 in top(f"{q['x']['title']} {r1}"), p2 in top(f"{q['d']['title']} {r2}")]
    with ThreadPoolExecutor(32) as ex:
        hit = list(ex.map(one, qs))
    names = ["question -> 1st passage", "question -> 2nd passage", "1st fact named -> its passage",
             "2nd fact named -> its passage"]
    out = {n: round(100 * sum(h[i] for h in hit) / len(hit), 1) for i, n in enumerate(names)}
    out = json.dumps({"questions": len(qs), "top": a.topk, **out})
    open(a.out, "w").write(out)
    print("[search] " + out)


if __name__ == "__main__":
    main()
