"""Answers that no rule settles are read by one judge model, the same for every run: is it the reference answer?
python scripts/lost_judge.py runs_lost/musique/* --data data_lost/musique --model Qwen/Qwen3-32B
Writes <run>/judge.jsonl {kind: ep | cb | probe, qid, cond, world, hop, yes}."""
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


def jobs(d, q):
    """(key, question, reference, answer) for every answer of this run that a judge has to read."""
    open_ = lambda r: not r["unknown"] and not r["rule"]
    for r in read_jsonl(os.path.join(d, "episodes.jsonl")):
        if open_(r):
            yield ("ep", r["qid"], r["cond"], r["world"], None), q[r["qid"]]["question"], q[r["qid"]]["answer"], r["prediction"]
    for r in read_jsonl(os.path.join(d, "closed.jsonl")):
        if open_(r):
            yield ("cb", r["qid"], None, None, None), q[r["qid"]]["question"], q[r["qid"]]["answer"], r["prediction"]
    for r in read_jsonl(os.path.join(d, "probes.jsonl")):
        if open_(r):
            p = q[r["qid"]]["hops"][r["hop"]]["probe"]
            yield ("probe", r["qid"], None, None, r["hop"]), p["question"], p["golds"][0], r["prediction"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    for k in ("--data", "--model"):
        ap.add_argument(k, required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    q = {r["qid"]: r for r in read_jsonl(os.path.join(a.data, "questions.jsonl"))}
    llm, lock, failed = LLM(a.model, a.base_url), threading.Lock(), 0
    for d in [d for d in a.runs if os.path.exists(os.path.join(d, "run.json"))]:
        path, meta = os.path.join(d, "judge.jsonl"), os.path.join(d, "judge.json")
        if os.path.exists(meta) and json.load(open(meta))["judge"] != a.model:
            sys.exit(f"[judge] {d} was judged by {json.load(open(meta))['judge']}, not {a.model}")
        done = {(r["kind"], r["qid"], r["cond"], r["world"], r["hop"]) for r in read_jsonl(path)}
        todo = [j for j in jobs(d, q) if j[0] not in done]
        if a.is_complete:
            if todo:
                raise SystemExit(3)
            continue
        json.dump({"judge": a.model}, open(meta, "w"))
        said = [0]

        def one(job):
            nonlocal failed
            (kind, qid, cond, world, hop), question, ref, pred = job
            try:
                ok = llm.chat(prompts.judge(question, ref, pred), 8).strip().lower().startswith("yes")
            except Exception as e:
                with lock:
                    failed += 1
                    if failed <= 5:
                        print(f"[judge] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                append(path, {"kind": kind, "qid": qid, "cond": cond, "world": world, "hop": hop, "yes": ok})
                said[0] += ok
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo))
        print(f"[judge] {d}: {len(todo)} asked, {said[0]} are the reference in other words", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
