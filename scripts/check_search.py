"""How easy is the search? For questions of one split: is a passage that states a fact among the first k, when the query is
the question itself, or the name of the fact ("<X> director", "<D> place of birth")? No model involved.
In the benchmark's own corpus that is the passage given for the fact; in Wikipedia, any passage that names the fact's
subject and its value (gaps/agent.py: states). Stops the job when even a named fact is hardly ever found: then the index
and the passages do not belong together."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.agent import facts_of, states  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--retriever", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--corpus", default="own", choices=["own", "wiki18"])
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=0, help="only this many questions, picked by a hash (0: all)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("[search] " + open(a.out).read())
        return
    with open(os.path.join(a.data, f"corpus.{a.corpus}.json")) as f:
        s = RemoteDenseSearch(JsonlCorpus(json.load(f)["corpus"]), a.retriever)
    qs = [q for q in read_jsonl(os.path.join(a.data, "questions.jsonl")) if q["split"] == a.split]
    qs = sorted(qs, key=lambda q: hashlib.sha256(q["qid"].encode()).hexdigest())[:a.n or None]

    def one(q):
        r1, r2 = q["relations"]
        facts = facts_of(q)

        def found(docs, i):
            if a.corpus == "own":
                return any(d["id"] == q["passages"][i] for d in docs)
            return any(states(facts[i], d["id"], f"{d['title']}. {d['text']}", False) for d in docs)
        whole = s.search(q["question"], k=a.topk)
        return [found(whole, 0), found(whole, 1), found(s.search(f"{q['x']['title']} {r1}", k=a.topk), 0),
                found(s.search(f"{q['d']['title']} {r2}", k=a.topk), 1)]
    with ThreadPoolExecutor(32) as ex:
        hit = list(ex.map(one, qs))
    names = ["question -> 1st fact", "question -> 2nd fact", "1st fact named -> 1st fact", "2nd fact named -> 2nd fact"]
    out = {n: round(100 * sum(h[i] for h in hit) / len(hit), 1) for i, n in enumerate(names)}
    text = json.dumps({"corpus": a.corpus, "questions": len(qs), "top": a.topk, **out})
    if out[names[2]] < 25 and not os.environ.get("MOCK_LLM"):
        sys.exit(f"[search] STOP: a named fact is hardly ever found, the index does not fit the passages: {text}")
    with open(a.out, "w") as f:
        f.write(text)
    print("[search] " + text)


if __name__ == "__main__":
    main()
