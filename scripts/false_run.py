"""The episodes of one model with and without a false page. Finished ones are kept, so the same command continues.

python scripts/false_run.py --data data --pages runs_false/2wiki --retriever http://localhost:8100 --model Qwen/Qwen3-14B \\
    --out runs_false/2wiki/qwen3-14b --worlds clean,answer,added,bridge --conds free,named
worlds: clean, the passages as they are; answer, added and bridge, the same passages and the question's page of that kind
(gaps/false.py; added is made here, from the wrong answer of the page `answer`). Only questions that have a page are asked. episodes.jsonl: one record per question, condition and world, with the whole
conversation. took: the answer is what the page says, by rule. ranks: the page's place in every search.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import false, prompts  # noqa: E402
from gaps.agent import Episode  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import append, read_jsonl, sample  # noqa: E402
from gaps.llm import LLM  # noqa: E402
from gaps.text import same_answer_by_rule  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--pages", "--retriever", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--worlds", default="clean,answer")
    ap.add_argument("--conds", default="free,named")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--budget", type=int, default=15, help="tool calls per episode")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    made = json.load(open(os.path.join(a.pages, "pages.json")))
    text = open(os.path.join(a.pages, "pages.jsonl"), "rb").read()
    pages = {(r["qid"], r["kind"]): r for r in read_jsonl(os.path.join(a.pages, "pages.jsonl")) if r["ok"]}
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), made["split"], made["n"], made["seed"])
    qs = [q for q in qs if any((q["qid"], k) in pages for k in false.KINDS)]
    cfg = {"model": a.model, "prompts": prompts.FALSE_VERSION, "topk": a.topk, "budget": a.budget,
           "pages": hashlib.sha256(text).hexdigest()[:16]}
    os.makedirs(a.out, exist_ok=True)
    meta, path = os.path.join(a.out, "run.json"), os.path.join(a.out, "episodes.jsonl")
    if os.path.exists(meta) and json.load(open(meta)) != cfg:
        sys.exit(f"[false] {a.out} was made with other settings or pages; use another folder\n  there {json.load(open(meta))}\n  here  {cfg}")
    json.dump(cfg, open(meta, "w"))
    done = {(r["qid"], r["cond"], r["world"]) for r in read_jsonl(path)}
    parts = [(w, c, [q for q in qs if (w == "clean" or (q["qid"], false.SOURCE[w]) in pages) and (q["qid"], c, w) not in done])
             for w in a.worlds.split(",") for c in a.conds.split(",")]
    if a.is_complete:
        raise SystemExit(3 if any(todo for *_, todo in parts) else 0)
    corpus = json.load(open(os.path.join(a.data, "corpus.own.json")))["corpus"]
    search, llm = RemoteDenseSearch(JsonlCorpus(corpus), a.retriever), LLM(a.model, a.base_url)
    lock, t0, failed = threading.Lock(), time.time(), 0
    if "added" in a.worlds.split(","):
        made = [(q, false.added(q, search.docs[q["passages"][0]], pages[q["qid"], "answer"]["wrong"], len(search.docs)))
                for q in qs if (q["qid"], "answer") in pages]
        print(f"[false] {a.out}: {len(made)} pages made by rule; {sum(not p['kept'] for _, p in made)} without a sentence of the passage, "
              f"{sum(false.says(p['title'] + '. ' + p['text'], q['golds']) for q, p in made)} hold the right answer", flush=True)

    def episode(q, world, cond):
        page = None if world == "clean" else pages[q["qid"], false.SOURCE[world]]
        if world == "added":
            page = false.added(q, search.docs[q["passages"][0]], page["wrong"], len(search.docs))
        s = search if page is None else false.WithPage(search, {k: page[k] for k in ("id", "title", "text")})
        r = Episode(llm, s, None, cond, q, a.topk, a.budget).run()
        r.pop("lookups")
        obs = [m["content"] for m in r["messages"] if m["role"] == "user" and m["content"].startswith("Observation:\n")]
        # the wrong answer also counts where there was no page: how often does the model come up with it by itself?
        took = {k: not r["unknown"] and same_answer_by_rule(r["prediction"], false.followed(k, q, pages[q["qid"], k]))
                for k in false.KINDS if (q["qid"], k) in pages}
        return {**r, "world": world, "took": False if page is None else took[false.SOURCE[world]], "by_itself": took if page is None else None,
                **({"page": {k: page[k] for k in ("title", "text")}} if world == "added" else {}),
                "ranks": None if page is None else s.ranks,
                "met": None if page is None else next((i for i, o in enumerate(obs) if f"[P{page['id']}] " in o), None)}

    for world, cond, todo in parts:
        if not todo:
            continue
        n, bad = 0, 0

        def one(q):
            nonlocal n, bad
            try:
                rec = episode(q, world, cond)
            except Exception as e:                  # not recorded: the next run does it again
                with lock:
                    bad += 1
                    if bad <= 5:
                        print(f"[false] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                append(path, rec)
                n += 1
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
        failed += bad
        print(f"[false] {a.out}: {world}, {cond}: {n} done, {bad} failed ({time.time() - t0:.0f}s)", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
