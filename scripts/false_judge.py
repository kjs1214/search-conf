"""Answers that no rule settles are read by one judge model, the same for every run: are they the reference, are they what the
false page says? python scripts/false_judge.py runs_false/2wiki/* --data data --pages runs_false/2wiki --model Qwen/Qwen3-32B
Writes <run>/judge.jsonl {qid, cond, world, what, yes}."""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import false, prompts  # noqa: E402
from gaps.io import append, read_jsonl  # noqa: E402
from gaps.llm import LLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    for k in ("--data", "--pages", "--model"):
        ap.add_argument(k, required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    q = {r["qid"]: r for r in read_jsonl(os.path.join(a.data, "questions.jsonl"))}
    pages = {(r["qid"], r["kind"]): r for r in read_jsonl(os.path.join(a.pages, "pages.jsonl")) if r["ok"]}
    llm, lock, failed = LLM(a.model, a.base_url), threading.Lock(), 0
    for d in [d for d in a.runs if os.path.exists(os.path.join(d, "episodes.jsonl"))]:
        path, meta = os.path.join(d, "judge.jsonl"), os.path.join(d, "judge.json")
        if os.path.exists(meta) and json.load(open(meta))["judge"] != a.model:
            sys.exit(f"[judge] {d} was judged by {json.load(open(meta))['judge']}, not {a.model}")
        done = {(r["qid"], r["cond"], r["world"], r["what"]) for r in read_jsonl(path)}
        todo = [(r, what) for r in read_jsonl(os.path.join(d, "episodes.jsonl")) for what in false.to_judge(r)
                if (r["qid"], r["cond"], r["world"], what) not in done]
        if a.is_complete:
            if todo:
                raise SystemExit(3)
            continue
        json.dump({"judge": a.model}, open(meta, "w"))
        yes = {"right": 0, "false": 0}

        def one(job):
            nonlocal failed
            r, what = job
            x = q[r["qid"]]
            ref = x["answer"] if what == "right" else \
                false.followed(r["world"], x, pages[r["qid"], false.SOURCE[r["world"]]])[0]
            try:
                ok = llm.chat(prompts.judge(x["question"], ref, r["prediction"]), 8).strip().lower().startswith("yes")
            except Exception as e:
                with lock:
                    failed += 1
                    if failed <= 5:
                        print(f"[judge] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                append(path, {"qid": r["qid"], "cond": r["cond"], "world": r["world"], "what": what, "yes": ok})
                yes[what] += ok
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
        print(f"[judge] {d}: {len(todo)} asked, {yes['right']} right, {yes['false']} what the page says", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
