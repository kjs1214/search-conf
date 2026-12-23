"""Answers that are not the reference by rule are read by one judge model, the same for every run.
python scripts/judge.py runs/a runs/b --model Qwen/Qwen3-32B
Writes <run>/judge.jsonl {qid, cond, yes}. "unknown" is wrong and a rule match is right without asking."""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import prompts  # noqa: E402
from gaps.io import append, read_jsonl  # noqa: E402
from gaps.llm import LLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    q = {r["qid"]: r for r in read_jsonl(os.path.join(a.data, "questions.jsonl"))}
    llm, lock, failed = LLM(a.model, a.base_url), threading.Lock(), 0
    for d in a.runs:
        path, meta = os.path.join(d, "judge.jsonl"), os.path.join(d, "judge.json")
        if os.path.exists(meta) and json.load(open(meta))["judge"] != a.model:
            sys.exit(f"[judge] {d} was judged by {json.load(open(meta))['judge']}, not {a.model}")
        if os.path.isdir(d) and not a.is_complete:
            json.dump({"judge": a.model}, open(meta, "w"))
        done = {(r["qid"], r["cond"]) for r in read_jsonl(path)}
        recs = read_jsonl(os.path.join(d, "episodes.jsonl")) + read_jsonl(os.path.join(d, "closed.jsonl"))
        todo = [r for r in recs if not r["rule"] and not r["unknown"] and (r["qid"], r["cond"]) not in done]
        yes = 0
        if a.is_complete:
            if todo:
                raise SystemExit(3)
            continue

        def one(r):
            nonlocal yes, failed
            try:
                t = llm.chat(prompts.judge(q[r["qid"]]["question"], q[r["qid"]]["answer"], r["prediction"]), 8)
            except Exception as e:
                with lock:
                    failed += 1
                    if failed <= 5:
                        print(f"[judge] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            ok = t.strip().lower().startswith("yes")
            with lock:
                append(path, {"qid": r["qid"], "cond": r["cond"], "yes": ok})
                yes += ok
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
        print(f"[judge] {d}: {len(todo)} asked, {yes} yes", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
