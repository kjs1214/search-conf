"""All episodes of one model with the two published methods (gaps/hosts.py), into the same episodes.jsonl as the other
conditions, on the same questions. Finished ones are kept, so the same command continues an interrupted run.

python scripts/run_hosts.py --data data --retriever http://localhost:8100 --code DIR --model Qwen/Qwen3-32B --out runs/qwen3-32b
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import hosts, prompts  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import append, read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Thin, Wrong  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--retriever", "--code", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--conds", default="cog,cogf,tog2,tog2f")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    # the questions are those of the other conditions: their settings are read, not given again
    meta = os.path.join(a.out, "run.json")
    if not os.path.exists(meta):
        sys.exit(f"[hosts] {a.out} has no run of the other conditions; run them first")
    cfg = {"corpus": "own", **json.load(open(meta))}
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    if (cfg["model"], cfg["corpus"], cfg["questions"], cfg["prompts"]) != (a.model, "own", sha, prompts.VERSION):
        sys.exit(f"[hosts] {a.out} was made with other settings: {cfg}")
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), cfg["split"], cfg["n"], cfg["seed"], cfg.get("flat", False))
    path = os.path.join(a.out, "episodes.jsonl")
    done = {(r["qid"], r["cond"]) for r in read_jsonl(path)}
    jobs = {c: [q for q in qs if (q["qid"], c) not in done and (q["added"] or not hosts.CONDITIONS[c][1])] for c in a.conds.split(",")}
    if a.is_complete:
        raise SystemExit(3 if any(jobs.values()) else 0)
    kg = KG(os.path.join(a.data, "kg"))
    if cfg.get("drop"):                                  # drop.sh: the same KB as the other conditions of this folder
        kg = Thin(kg, cfg["drop"] / 100, cfg["drop_seed"])
        print(f"[hosts] the KB without {cfg['drop']}% of its facts: {kg.deleted:,} deleted, {len(kg.fact_rel):,} left", flush=True)
    if cfg.get("wrong"):                                 # wrong.sh: the same wrong facts as the other conditions of this folder
        kg = Wrong(kg, cfg["wrong"] / 100, cfg["wrong_seed"])
        print(f"[hosts] the KB with {cfg['wrong']}% of its facts stated wrongly: {kg.wrong:,} of {len(kg.fact_rel):,}", flush=True)
    docs = JsonlCorpus(json.load(open(os.path.join(a.data, "corpus.own.json")))["corpus"])
    t0 = time.time()
    kb, pages = hosts.HostKB(kg), hosts.Pages(docs, RemoteDenseSearch(docs, a.retriever), kg)
    emb, talk = hosts.Embedder(mock=bool(os.environ.get("MOCK_LLM"))), hosts.Talk(a.model, a.base_url)
    print(f"[hosts] KB, pages and encoder ready ({time.time() - t0:.0f}s)", flush=True)
    # all conditions share one pool: the last, longest questions of one condition run next to the first ones of the next,
    # so that the GPU does not wait for them
    lock, down = threading.Lock(), threading.Event()
    methods = {w: hosts.METHODS[w](a.code, talk, emb, pages) for w in dict.fromkeys(hosts.CONDITIONS[c][0] for c in jobs)}
    at = {c: dict(n=0, bad=0, tokens=0, errors=Counter(), since=None) for c in jobs}

    def one(job):
        cond, q = job
        s, size, rec = at[cond], len(jobs[cond]), None
        with lock:
            s["since"] = s["since"] or time.time()
        if not down.is_set():
            try:
                rec = hosts.episode(methods[hosts.CONDITIONS[cond][0]], talk, kb, pages, q, cond)
            except (Exception, hosts.ServerDown) as e:  # not recorded: the next run does it again
                gone = isinstance(e, hosts.ServerDown) and not talk.alive()
                with lock:
                    if gone and not down.is_set():
                        down.set()
                        print("[hosts] the model server is gone; what is left waits for the next run", flush=True)
                    if s["bad"] < 5:
                        print(f"[hosts] {cond}, failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        with lock:
            if rec is None:
                s["bad"] += 1
            else:
                append(path, rec)
                s["n"] += 1
                s["tokens"] += rec["host"]["prompt_tokens"] + rec["host"]["completion_tokens"]
                if rec["host"]["error"]:
                    s["errors"][rec["host"]["error"]] += 1
            n, t = s["n"], time.time() - s["since"]
            if s["n"] + s["bad"] == size:
                print(f"[hosts] {cond}: {n} done in {t:.0f}s, {s['bad']} failed, {sum(s['errors'].values())} stopped by an error in the "
                      f"method's code ({s['tokens'] / max(n, 1):,.0f} tokens a question)", flush=True)
                for e, k in s["errors"].most_common(4):
                    print(f"[hosts]   {k} x {e}", flush=True)
            elif rec and n % 100 == 0:
                print(f"[hosts] {cond}: {n}/{size} ({t:.0f}s)", flush=True)
    work = [(c, q) for c, todo in jobs.items() for q in todo]
    print("[hosts] to do: " + ", ".join(f"{c} {len(todo)}" for c, todo in jobs.items()), flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, work))
    failed = sum(s["bad"] for s in at.values())
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
