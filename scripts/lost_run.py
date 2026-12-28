"""One model on the questions of one benchmark, with passages taken away. Finished records are kept, so the same command continues.

python scripts/lost_run.py --data data_lost/musique --retriever http://localhost:8122 --model Qwen/Qwen3-14B \\
    --out runs_lost/musique/qwen3-14b --worlds clean,lost_first,lost_last,lost_all --conds free,free_fallback --n 300 --choice-n 60
  closed.jsonl     the question without any tool, once per question
  probes.jsonl     the fact of each hop asked alone, without any tool (benchmarks that have the facts written down)
  episodes.jsonl   one record per question, condition and world, with the whole conversation
                   cut: the hops whose passage was gone. saw: per hop, the step at which its passage was shown (None: never).
                   shown: a passage that the agent was shown held the answer in one of its forms
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import lost, prompts  # noqa: E402
from gaps.agent import Episode  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import append, read_jsonl  # noqa: E402
from gaps.llm import LLM  # noqa: E402
from gaps.text import is_unknown, same_answer_by_rule  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--retriever", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--worlds", default=",".join(lost.WORLDS))
    ap.add_argument("--conds", default="free,free_fallback")
    ap.add_argument("--n", type=int, default=300, help="questions with an open answer")
    ap.add_argument("--choice-n", type=int, default=60, help="questions that offer a choice (reported apart)")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--budget", type=int, default=15, help="tool calls per episode")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    worlds, conds = a.worlds.split(","), a.conds.split(",")
    if bad := [w for w in worlds if w not in lost.WORLDS] + [c for c in conds if not prompts.CONDITIONS.get(c, {}).get("plain")]:
        sys.exit(f"[lost] not a world or a condition of this test: {bad}")
    info = json.load(open(os.path.join(a.data, "info.json")))
    qs = lost.pick(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.n, a.seed, a.choice_n)
    cfg = {"model": a.model, "prompts": prompts.LOST_VERSION, "topk": a.topk, "budget": a.budget, "seed": str(a.seed),
           "data": [info["version"], info["sha"][:16]]}
    os.makedirs(a.out, exist_ok=True)
    meta = os.path.join(a.out, "run.json")
    if os.path.exists(meta) and json.load(open(meta)) != cfg:
        sys.exit(f"[lost] {a.out} was made with other settings or data; use another folder\n  there {json.load(open(meta))}\n  here  {cfg}")
    closed, probes, eps = (os.path.join(a.out, n) for n in ("closed.jsonl", "probes.jsonl", "episodes.jsonl"))
    did = {r["qid"] for r in read_jsonl(closed)}
    todo_closed = [q for q in qs if q["qid"] not in did]
    did = {(r["qid"], r["hop"]) for r in read_jsonl(probes)}
    todo_probes = [(q, i) for q in qs for i, h in enumerate(q["hops"]) if h["probe"] and (q["qid"], i) not in did]
    did = {(r["qid"], r["cond"], r["world"]) for r in read_jsonl(eps)}
    parts = [(w, c, [q for q in qs if (q["qid"], c, w) not in did]) for w in worlds for c in conds]
    if a.is_complete:
        raise SystemExit(3 if todo_closed or todo_probes or any(t for *_, t in parts) else 0)
    json.dump(cfg, open(meta, "w"))
    llm, lock, t0, failed = LLM(a.model, a.base_url), threading.Lock(), time.time(), 0

    def batch(what, jobs, do, path):
        nonlocal failed
        if not jobs:
            return
        n, bad = 0, 0

        def one(job):
            nonlocal n, bad
            try:
                rec = do(job)
            except Exception as e:                  # not recorded: the next run does it again
                with lock:
                    bad += 1
                    if bad <= 5:
                        print(f"[lost] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                append(path, rec)
                n += 1
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
        failed += bad
        print(f"[lost] {a.out}: {what}: {n} done, {bad} failed ({time.time() - t0:.0f}s)", flush=True)

    def no_tools(question, golds):
        p = llm.chat([{"role": "user", "content": prompts.CLOSED_BOOK.format(q=question)}], 48).strip()
        return {"prediction": p, "unknown": is_unknown(p), "rule": not is_unknown(p) and same_answer_by_rule(p, golds)}

    batch("no tools", todo_closed, lambda q: {"qid": q["qid"], "cat": q["cat"], **no_tools(q["question"], q["golds"])}, closed)
    batch("single facts", todo_probes,
          lambda j: {"qid": j[0]["qid"], "hop": j[1], **no_tools(j[0]["hops"][j[1]]["probe"]["question"], j[0]["hops"][j[1]]["probe"]["golds"])},
          probes)
    if any(t for *_, t in parts):
        corpus = json.load(open(os.path.join(a.data, "corpus.own.json")))["corpus"]
        search = RemoteDenseSearch(JsonlCorpus(corpus), a.retriever)

        def episode(q, world, cond):
            away = lost.gone(q, world)
            r = Episode(llm, lost.Without(search, away) if away else search, None, cond, q, a.topk, a.budget).run()
            r.pop("lookups")
            return {**r, "world": world, "cut": lost.cut(q, world), "shown": lost.shown_answer(r["messages"], q["golds"])}

        for world, cond, todo in parts:
            batch(f"{world}, {cond}", todo, lambda q, w=world, c=cond: episode(q, w, c), eps)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
