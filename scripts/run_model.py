"""All episodes of one model. Finished ones are kept, so the same command continues an interrupted run.

python scripts/run_model.py --data data --retriever http://localhost:8100 --model Qwen/Qwen3-14B --out runs/qwen3-14b
Questions: of the --split half, per category the first --n in an order given by --seed. Nothing is filtered.
--flat: the first --n of the half whatever their category. --drop P: the KB without P % of its facts (drop.sh).
--wrong P: the KB with P % of its facts stated wrongly (wrong.sh).
--corpus: which passages are searched, "own" (the benchmark's paragraphs) or "wiki18" (all of Wikipedia, 2018); everything
else is the same. episodes.jsonl: one record per question and condition, with the whole conversation. closed.jsonl: the
model's answer without any tool (once, with "own"). run.json: the settings; records made with other settings are not mixed.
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
from gaps import prompts  # noqa: E402
from gaps.agent import Episode  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import append, read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Thin, View, Wrong  # noqa: E402
from gaps.llm import LLM  # noqa: E402
from gaps.text import is_unknown, same_answer_by_rule  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--retriever", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--corpus", default="own", choices=["own", "wiki18"])
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--conds", default="s0,2,2r,2f,2b")
    ap.add_argument("--n", type=int, default=150, help="questions per category")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--budget", type=int, default=15, help="tool calls per episode")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    ap.add_argument("--flat", action="store_true", help="the first --n questions of the split, whatever their category")
    ap.add_argument("--drop", type=int, default=0, help="%% of the KB's facts that are deleted (drop.sh)")
    ap.add_argument("--drop-seed", type=int, default=1)
    ap.add_argument("--wrong", type=int, default=0, help="%% of the KB's facts that are stated wrongly (wrong.sh)")
    ap.add_argument("--wrong-seed", type=int, default=1)
    ap.add_argument("--no-closed", action="store_true", help="without the answers the model gives with no tool")
    a = ap.parse_args()
    if a.drop and a.wrong:
        sys.exit("[run] --drop and --wrong together: not made yet")
    os.makedirs(a.out, exist_ok=True)
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"model": a.model, "prompts": prompts.VERSION, "split": a.split, "seed": a.seed, "n": a.n, "topk": a.topk,
           "budget": a.budget, "questions": sha, "corpus": a.corpus}
    if a.flat or a.drop:                                 # only the runs of drop.sh have these
        cfg.update(flat=a.flat, drop=a.drop, drop_seed=a.drop_seed)
    if a.wrong:                                          # only the runs of wrong.sh at a level above 0 have these
        cfg.update(wrong=a.wrong, wrong_seed=a.wrong_seed)
    meta = os.path.join(a.out, "run.json")
    old = {"corpus": "own", **json.load(open(meta))} if os.path.exists(meta) else None
    if old and old != cfg and a.flat and {**old, "n": a.n} == cfg and old["n"] < a.n:
        # a flat sample only grows at its end: the questions that were run are among the present ones
        print(f"[run] {a.out}: {old['n']:,} questions before, {a.n:,} now; the records that are there stay")
    elif old and old != cfg:
        contained = json.load(open(os.path.join(a.data, "data.json")))["extends"]
        if {**old, "questions": sha} != cfg or old["questions"] not in contained:
            sys.exit(f"[run] {a.out} was made with other settings; use another RUNS_DIR\n  there {old}\n  here  {cfg}")
        print(f"[run] {a.out}: made with a smaller question file that the present one contains unchanged; its records stay")
    if old != cfg:
        json.dump(cfg, open(meta + ".part", "w"))
        os.replace(meta + ".part", meta)
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.seed, a.flat)
    eps, closed = os.path.join(a.out, "episodes.jsonl"), os.path.join(a.out, "closed.jsonl")
    done = {(r["qid"], r["cond"]) for r in read_jsonl(eps)}
    done_closed = {r["qid"] for r in read_jsonl(closed)}
    jobs = {c: [q for q in qs if (q["qid"], c) not in done and (q["added"] or not prompts.CONDITIONS[c]["filled"])]
            for c in a.conds.split(",")}
    todo_closed = [q for q in qs if q["qid"] not in done_closed] if a.corpus == "own" and not a.no_closed else []
    if a.is_complete:
        raise SystemExit(3 if todo_closed or any(jobs.values()) else 0)
    kg = KG(os.path.join(a.data, "kg"))
    if a.drop:
        kg = Thin(kg, a.drop / 100, a.drop_seed)
        print(f"[run] the KB without {a.drop}% of its facts: {kg.deleted:,} deleted, {len(kg.fact_rel):,} left", flush=True)
    if a.wrong:
        kg = Wrong(kg, a.wrong / 100, a.wrong_seed)
        print(f"[run] the KB with {a.wrong}% of its facts stated wrongly: {kg.wrong:,} of {len(kg.fact_rel):,}", flush=True)
    corpus = json.load(open(os.path.join(a.data, f"corpus.{a.corpus}.json")))["corpus"]
    search = RemoteDenseSearch(JsonlCorpus(corpus), a.retriever)
    llm = LLM(a.model, a.base_url)
    lock, t0 = threading.Lock(), time.time()
    failed = 0

    def batch(name, jobs, work, path):
        nonlocal failed
        print(f"[run] {name}: {len(jobs)} to do", flush=True)
        n, bad = 0, 0

        def one(j):
            nonlocal n, bad
            try:
                rec = work(j)
            except Exception as e:                  # not recorded: the next run does it again
                with lock:
                    bad += 1
                    if bad <= 5:
                        print(f"[run] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                append(path, rec)
                n += 1
                if n % 200 == 0:
                    print(f"[run] {name}: {n}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
        failed += bad

    def ask(q):
        p = llm.chat([{"role": "user", "content": prompts.CLOSED_BOOK.format(q=q["question"])}], 48)
        p = (p.strip().splitlines() or [""])[0].strip().rstrip(".")
        return {"qid": q["qid"], "cond": "cb", "cat": q["cat"], "prediction": p, "unknown": is_unknown(p),
                "rule": not is_unknown(p) and same_answer_by_rule(p, q["golds"])}
    batch("no tools", todo_closed, ask, closed)
    for cond, todo in jobs.items():
        filled = prompts.CONDITIONS[cond]["filled"]
        batch(cond, todo, lambda q: Episode(llm, search, View(kg, q["added"] if filled else ()), cond, q, a.topk,
                                            a.budget, a.corpus == "own").run(), eps)
    print(f"[run] {a.model}, {a.corpus}: done in {time.time() - t0:.0f}s, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
