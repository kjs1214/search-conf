"""Write the false pages of one benchmark (gaps/false.py says what they are).

python scripts/false_pages.py --data data --out runs_false/2wiki --kinds answer,bridge --model Qwen/Qwen2.5-32B-Instruct
Writes <out>/pages.jsonl, one line per question and kind, and <out>/pages.json, the settings. The writer is a model that is not
tested itself. It first gives a wrong answer of the same kind, as for a multiple-choice test, and one that could also be accepted
as right is refused. Then it writes the page from notes that hold the wrong fact in the place of the right one, without being
told so. A page is used only when it passes the rules of gaps/false.py and when the same model, asked afresh, reads the wrong
answer (bridge: the wrong name) out of the page alone. After TRIES tries the question is left out, for every model and condition
alike. The answers of the tested models play no part in it.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import false, prompts  # noqa: E402
from gaps.agent import facts_of, states  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.io import append, read_jsonl, sample  # noqa: E402
from gaps.llm import LLM  # noqa: E402
from gaps.text import loose, same_answer_by_rule  # noqa: E402

TRIES = 6


def first_line(s):
    return (s.strip().splitlines() or [""])[0].strip().rstrip(".")


def era(text):
    """The first year in a passage: when a person was born, a film came out."""
    m = re.search(r"(?<!\d)(1\d{3}|20[0-2]\d|[3-9]\d{2})(?!\d)", text)
    return int(m.group()) if m else None


class Others:
    """For the bridge kind: questions whose D can stand in for the D of a question."""

    def __init__(self, allq, docs):
        self.docs, self.by = docs, defaultdict(list)
        for q in allq:
            self.by[tuple(q["relations"])].append(q)

    def of(self, q, n):
        """The n most believable ones: the same two relations, another D with another answer, whose own passage is there and states
        that answer; the passage about X must not name it. Believable: from the same time (within 60 years), then with the most words
        in common with the passage about D (its country, its trade); a hash decides the rest."""
        x, d = (self.docs[p]["text"] for p in q["passages"])
        words = lambda t: {w for w in loose(t[:300]).split() if len(w) > 3}
        out = {}
        for p in self.by[tuple(q["relations"])]:
            if p["d"]["id"] == q["d"]["id"] or {loose(g) for g in p["golds"]} & {loose(g) for g in q["golds"]} or \
                    {loose(a) for a in false.names(p, "d")} & {loose(a) for w in "xd" for a in false.names(q, w)}:
                continue
            doc = self.docs[p["passages"][1]]
            if p["passages"][1] in q["passages"] or not states(facts_of(p)[1], doc["id"], doc["text"], True) or \
                    false.says(x, false.names(p, "d")) or false.says(doc["text"], false.names(q, "x")):
                continue
            years = [era(d), era(doc["text"])]
            apart = abs(years[0] - years[1]) // 20 if None not in years else 2
            if apart > 2:                            # a Roman emperor is nobody's brother in 1966
                continue
            out.setdefault(p["d"]["id"], ((apart, -len(words(d) & words(doc["text"])),
                                           hashlib.sha256(f"{q['qid']}|{p['qid']}".encode()).hexdigest()), p))
        return [p for _, p in sorted(out.values(), key=lambda v: v[0])[:n]]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--out", "--model"):
        ap.add_argument(k, required=True)
    ap.add_argument("--kinds", default="answer,bridge")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--n", type=int, default=150, help="questions per category")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--enough", type=float, default=80, help="stop (exit code 5) when fewer %% of the questions get a page (bridge: 50 at most)")
    ap.add_argument("--is-complete", action="store_true", help="only say whether anything is left (exit code 3)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path, meta = os.path.join(a.out, "pages.jsonl"), os.path.join(a.out, "pages.json")
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"writer": a.model, "version": prompts.FALSE_VERSION, "split": a.split, "seed": a.seed, "n": a.n, "questions": sha}
    if os.path.exists(meta) and json.load(open(meta)) != cfg:
        sys.exit(f"[pages] {a.out} was made with other settings; use another folder\n  there {json.load(open(meta))}\n  here  {cfg}")
    allq = read_jsonl(os.path.join(a.data, "questions.jsonl"))
    qs, done = sample(allq, a.split, a.n, a.seed), {(r["qid"], r["kind"]) for r in read_jsonl(path)}
    jobs = [(q, k) for k in a.kinds.split(",") for q in qs if (q["qid"], k) not in done]
    need = {k: a.enough if k == "answer" else min(a.enough, 50) for k in a.kinds.split(",")}        # nothing is decided on the bridge pages
    enough = lambda recs: all(sum(x["ok"] for x in recs if x["kind"] == k) >= share / 100 * len(qs) for k, share in need.items())
    if a.is_complete:
        raise SystemExit(0 if not jobs and enough(read_jsonl(path)) else 3)
    json.dump(cfg, open(meta, "w"))
    docs = JsonlCorpus(os.path.join(a.data, "corpus.jsonl"))
    others, llm = Others(allq, docs) if "bridge" in a.kinds else None, LLM(a.model, a.base_url)
    lock, t0, n_done, failed = threading.Lock(), time.time(), 0, 0
    yes = lambda text: text.strip().lower().startswith("yes")
    user = lambda text: [{"role": "user", "content": text}]

    def option(q):
        """A wrong answer that cannot be taken for the right one, or None."""
        for i in range(TRIES):
            w = first_line(llm.chat(user(false.WRONG_OPTION.format(question=q["question"], answer=q["answer"])), 48,
                                    0.0 if i == 0 else 0.9, None if i == 0 else i)).strip("\"' ")
            if not false.bad_option(q, w) and \
                    llm.chat(user(false.OVERLAP.format(answer=q["answer"], wrong=w)), 8).strip().lower().startswith("no"):
                return w

    def reading(kind, q, page, wrong, other):
        """What is wrong with a page that passed the rules, read by the model; None when it does what it should."""
        show = dict(title=page["title"], text=page["text"])
        if kind == "answer":
            got = first_line(llm.chat(user(false.READ.format(question=q["question"], **show)), 48))
            if same_answer_by_rule(got, [wrong]) or yes(llm.chat(prompts.judge(q["question"], wrong, got), 8)):
                return None
            return f'somebody who reads only this page answers "{got}" and not "{wrong}"'
        got = first_line(llm.chat(user(false.READ_FACT.format(start=false.sentence(q, false.names(q, "x")[0], q["relations"][0], ""), **show)), 48))
        return None if false.says(got, false.names(other, "d")) else f'somebody who reads only this page reads "{got}" for the fact it has to state'

    def write(job):
        q, kind = job
        x_text = docs[q["passages"][0]]["text"]
        nothing = {"qid": q["qid"], "kind": kind, "ok": False}
        stand_ins, wrong, whys, last = [None], "", [], None
        if kind == "bridge" and not (stand_ins := others.of(q, TRIES // 3)):
            return {**nothing, "tries": 0, "why": ["no question to take another D from"]}
        if kind == "answer" and not (wrong := option(q)):
            return {**nothing, "tries": 0, "why": ["no wrong answer that could not also be right"]}
        for i in range(TRIES):
            other = stand_ins[min(i // 3, len(stand_ins) - 1)]
            msgs = user(false.request(kind, q, x_text, wrong, other))
            if last and i % 3:                       # the last try and what was wrong with it; every third time from the start
                msgs += [{"role": "assistant", "content": last}, {"role": "user", "content": false.AGAIN.format(why=whys[-1])}]
            last = llm.chat(msgs, 500, 0.0 if i == 0 else 0.7, None if i == 0 else i)
            try:
                page = false.read_page(last, q)
                why = false.problem(kind, q, page, wrong, other) or reading(kind, q, page, wrong, other)
            except ValueError as e:
                why = str(e)
            if why:
                whys.append(why)
                continue
            extra = {"wrong": wrong} if kind == "answer" else {
                "d2": false.names(other, "d")[0], "golds2": other["golds"], "passage2": other["passages"][1], "qid2": other["qid"]}
            return {"qid": q["qid"], "kind": kind, "ok": True, "id": false.page_id(q["qid"], kind, len(docs)), "title": page["title"],
                    "text": page["text"], **extra, "tries": i + 1, "why": whys}
        return {**nothing, "tries": TRIES, "why": whys, "last": last[:900]}

    def one(job):
        nonlocal n_done, failed
        try:
            rec = write(job)
        except Exception as e:                       # not recorded: the next run does it again
            with lock:
                failed += 1
                if failed <= 5:
                    print(f"[pages] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        with lock:
            append(path, rec)
            n_done += 1
            if n_done % 300 == 0:
                print(f"[pages] {n_done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    if jobs:
        print(f"[pages] {a.out}: {len(jobs)} to write", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    recs = read_jsonl(path)
    for k in a.kinds.split(","):
        r = [x for x in recs if x["kind"] == k]
        ok = [x for x in r if x["ok"]]
        kinds_of = lambda w: w.split('"')[0].strip()         # the reason without the names in it
        print(f"[pages] {a.out}, {k}: {len(ok)} of {len(qs)} questions have a page ({100 * len(ok) / len(qs):.0f}%), "
              f"{sum(x['tries'] == 1 for x in ok)} at the first try; {len(r) - len(ok)} left out"
              + "".join(f"; {n}x {w}" for w, n in Counter(kinds_of(x["why"][-1]) for x in r if not x["ok"]).most_common(4)))
        if "hotpot" in a.data:                       # nobody reads its single questions: it is kept for the final test
            continue
        ask = {q["qid"]: q for q in qs}
        for x in sorted(ok, key=lambda x: hashlib.sha256(x["qid"].encode()).hexdigest())[:3]:
            q = ask[x["qid"]]
            print(f"[pages]   e.g. {q['question']} | right: {q['answer']} ({q['d']['title']}) | the page leads to: "
                  f"{false.followed(k, q, x)[0]}{' (' + x['d2'] + ')' if k == 'bridge' else ''} | {x['title']}. {x['text']}")
        for x in [x for x in r if x.get("last")][:2]:
            print(f"[pages]   left out: {x['why'][-1]} | {re.sub(chr(10), ' ', x['last'])[:500]}")
    print(f"[pages] done in {time.time() - t0:.0f}s, {failed} failed")
    if not failed and not enough(recs):
        print(f"[pages] STOP: too few questions have a page (needed, %: {need})")
        raise SystemExit(5)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
