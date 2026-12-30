"""What the passages say about each question's two facts when a share of them is gone or states a fact wrongly (text.sh).
CPU, a minute.

python scripts/text_facts.py --data data --lost 40 --stated 40 --n 1000 --out runs_text/2wiki/facts_text.json
Levels: 0, the passages as they are; 100 + p, p % of the titles are gone; 200 + p, p % of the facts' passages state them wrongly.
Per level and fact one letter:
  1  the passage of the fact is there and shows the fact's value
  x  it states a wrong value in the fact's place
  0  it is gone, or it never showed the value (then nothing can be stated wrongly either)
The plan: the value a fact gets when it is stated wrongly. For the first fact it is the bridge of another question with the same
two relations (with the same first relation when there is none); for the second fact the answer of another question with the same
second relation (when there is none: another answer of the same kind, a date for a date). Which one is fixed by a hash of the
question's id and the seed. A fact can be stated wrongly ("ok") when, after the replacement, its passage no longer shows the right
value by the agent's own test (gaps/agent.py, states) and shows the wrong one.
Writes {"levels": [...], "has": {qid: [...]}, "plan": {qid: {"1": {...}, "2": {...}}}, ...}. The plan holds wrong statements about
real people and works: it stays in the runs folder, which is not part of the repository.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from gaps.agent import READ, SHOWN, facts_of, states  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.io import read_jsonl, sample  # noqa: E402
from gaps.text import key, parse_date, same_answer_by_rule  # noqa: E402
from gaps.textworld import lost_number, restate, stated_number, unit, written  # noqa: E402

TRIES = 12               # other questions looked at for a value that can stand in the passage


def name(level):
    return "as they are" if not level else f"{level % 100} % of the titles gone" if level < 200 else f"{level % 100} % stated wrongly"


class Pool:
    """The questions whose value may stand in for another question's own, by kind (the order is that of the questions' ids)."""

    def __init__(self, questions):
        self.pair, self.first, self.second, self.kind, self.every = {}, {}, {}, {}, questions
        for o in questions:
            date = parse_date(o["answer"]) is not None
            self.pair.setdefault(tuple(o["relations"]), []).append(o)
            self.first.setdefault(o["relations"][0], []).append(o)
            self.second.setdefault((o["relations"][1], date), []).append(o)
            self.kind.setdefault(date, []).append(o)

    def others(self, q, place):
        """The nearest kind that has another question, and which of its questions may be used."""
        if place == 1:
            mine = {key(q[k][n]) for k in ("x", "d") for n in ("title", "label")}
            lists = (self.pair.get(tuple(q["relations"]), []), self.first.get(q["relations"][0], []), self.every)
            fits = lambda o: o["qid"] != q["qid"] and not {key(o["d"]["title"]), key(o["d"]["label"])} & mine
        else:
            date = parse_date(q["answer"]) is not None
            lists = (self.second.get((q["relations"][1], date), []), self.kind.get(date, []))
            fits = lambda o: o["qid"] != q["qid"] and not same_answer_by_rule(o["answer"], q["golds"])
        return next((x for x in lists if len(x) > 1), []), fits


def plan_of(q, pool, docs, seed):
    """For the two facts of a question: the wrong value, the names it replaces, the passage's title and the fact's number."""
    out, facts = {}, facts_of(q)
    for place, (fact, pid) in enumerate(zip(facts, q["passages"]), 1):
        d = docs[pid]
        title, text = d["title"], d["text"]
        names = written(q["d"]["title"], q["d"]["label"], q["d"].get("also")) if place == 1 else written(q["y"]["label"], *q["golds"])
        was = states(fact, pid, f"{title}. {text}"[:READ], True)
        f = {"title": title, "pid": pid, "names": names, "u": stated_number(title, place, seed), "there": was, "ok": False, "new": None}
        cand, fits = pool.others(q, place)
        start, tried = (int(unit(f"pick|{q['qid']}|{place}", seed) * len(cand)) if cand else 0), 0
        for k in range(len(cand) if was else 0):
            o = cand[(start + k) % len(cand)]
            if not fits(o):
                continue
            new = o["d"]["label"] if place == 1 else o["answer"]
            now = f"{title}. {restate(text, names, new)}"
            if not states(fact, pid, now[:READ], True) and key(new) in key(now[:READ]):
                f.update(ok=True, new=new, first=key(new) in key(now[:SHOWN]), by=o["qid"])
                if place == 1:                       # where the wrong bridge leads
                    f.update(id=o["d"]["id"], bridge=o["d"]["title"], leads=o["golds"] if o["relations"][1] == q["relations"][1] else [])
                break
            tried += 1
            if tried >= TRIES:
                break
        out[str(place)] = f
    return out


def letters(plan, level, seed):
    out = ""
    for place in ("1", "2"):
        f = plan[place]
        if not f["there"] or (100 <= level < 200 and lost_number(f["title"], seed) < (level - 100) / 100):
            out += "0"
        else:
            out += "x" if level >= 200 and f["ok"] and f["u"] < (level - 200) / 100 else "1"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lost", default="40", help="%% of the titles that are gone (several: 20,40,60; none: an empty string)")
    ap.add_argument("--stated", default="40", help="%% of the facts' passages that state them wrongly")
    ap.add_argument("--seed", type=int, default=1, help="of what is gone and what is wrong")
    ap.add_argument("--drop-seed", type=int, default=1, help="what the runs' settings say: the KB is as it is")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--sample-seed", type=int, default=1)
    a = ap.parse_args()
    shares = lambda s: sorted({int(x) for x in s.split(",") if x.strip()})
    levels = [0, *(100 + p for p in shares(a.lost)), *(200 + p for p in shares(a.stated))]
    sha = hashlib.sha256(open(os.path.join(a.data, "questions.jsonl"), "rb").read()).hexdigest()[:16]
    cfg = {"kind": "text", "levels": levels, "seed": a.seed, "drop_seed": a.drop_seed, "split": a.split, "n": a.n,
           "sample_seed": a.sample_seed, "questions": sha}
    bench = json.load(open(os.path.join(a.data, "data.json"))).get("benchmark", "2wiki")
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if {k: old.get(k) for k in cfg} == cfg:
            print(f"[facts] {a.out} is ready")
            return table(bench, old)
        fixed = [k for k in cfg if k not in ("levels", "n")]          # more levels or more questions: made again
        if [old.get(k) for k in fixed] != [cfg[k] for k in fixed] or old.get("n", 0) > a.n:
            sys.exit(f"[facts] {a.out} was made with other settings; use another folder\n  there "
                     f"{ {k: old.get(k) for k in cfg} }\n  here  {cfg}")
    pool = Pool(sorted((q for q in read_jsonl(os.path.join(a.data, "questions.jsonl")) if "x" in q), key=lambda q: q["qid"]))
    qs = sample(read_jsonl(os.path.join(a.data, "questions.jsonl")), a.split, a.n, a.sample_seed, flat=True)
    docs = JsonlCorpus(json.load(open(os.path.join(a.data, "corpus.own.json")))["corpus"])
    out = dict(cfg, has={}, plan={})
    for q in qs:
        if "x" not in q:                             # a question without written facts
            out["has"][q["qid"]] = ["" for _ in levels]
            continue
        p = out["plan"][q["qid"]] = plan_of(q, pool, docs, a.seed)
        out["has"][q["qid"]] = [letters(p, level, a.seed) for level in levels]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    part = f"{a.out}.{os.getpid()}.part"                 # its own name: several jobs may come here at the same time
    with open(part, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(part, a.out)
    table(bench, out)


def table(bench, f):
    known = [h for h in f["has"].values() if h[0]]
    facts = [x for p in f["plan"].values() for x in p.values()]
    n = len(known)
    print(f"[facts] {bench}: {len(f['has']):,} questions of {f['split']}. Of their {len(facts):,} facts, the passage shows the value of "
          f"{sum(x['there'] for x in facts):,}; {sum(x['ok'] for x in facts):,} can be stated wrongly"
          f" ({sum(bool(x.get('first')) for x in facts):,} with the wrong value in the part a search shows).")
    if not n:
        return
    print("[facts]   Of the two passages a question needs (% of the questions): there and right / one gone or wrong / both")
    for i, level in enumerate(f["levels"]):
        c = Counter(h[i].count("1") for h in known)
        print(f"[facts]   {name(level):>32}   {100 * c[2] / n:5.1f}   {100 * c[1] / n:5.1f}   {100 * c[0] / n:5.1f}")


if __name__ == "__main__":
    main()
