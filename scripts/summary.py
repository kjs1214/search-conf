"""The control condition (s0b) and the two published methods next to the conditions they are compared with, own paragraphs,
in tables short enough for one screen of a job's log.

python scripts/summary.py --bench hotpot=data_hotpot:runs_hotpot 2wiki=data:runs --models qwen3-14b ... --out summary.md
--gate   only the question that decides whether the methods are run at all: does an agent that sees the KB in every step do
         better than the same agent without it, in at least one benchmark? Exit code 4 when it does not in either.
--try    after a small try: did the methods run as they should? Exit code 6 when their code stops or fails too often.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report  # noqa: E402
from gaps import hosts, prompts  # noqa: E402
from gaps.io import CATS, GAPS, read_jsonl  # noqa: E402
from report import Run, Set, ci, fmt, table  # noqa: E402

CONDS = ["s0", "s0b", "2b", "2bf", "tog2", "tog2f", "cog", "cogf"]
FILLED = {c: hosts.CONDITIONS[c][1] if c in hosts.CONDITIONS else prompts.CONDITIONS[c]["filled"] for c in CONDS}
CONTROL = [("2b", "s0b", "gaps"), ("2b", "s0b", "NP"), ("2b", "s0b", "all"), ("s0b", "s0", "gaps"), ("s0b", "s0", "all")]
METHODS = [("2bf", "2b", "gaps"), ("tog2f", "tog2", "gaps"), ("cogf", "cog", "gaps"), ("cogf", "cog", "NA"), ("cogf", "cog", "NB"),
           ("cogf", "cog", "NN"), ("tog2", "2b", "gaps"), ("cog", "2b", "gaps"), ("cog", "2b", "NP"), ("cog", "2b", "all"),
           ("cog", "tog2", "gaps"), ("cog", "s0b", "gaps"), ("cogf", "2bf", "gaps")]
PAIRS = [("2bf", "2b"), ("tog2f", "tog2"), ("cogf", "cog")]
MISSING = {"NP": (), "NA": (0,), "NB": (1,), "NN": (0, 1)}
FAILED_STEP, STOPPED = 20, 2            # % of the questions; more than this, and a method's result is not read


class R(Run):
    def __init__(self, d, allq):
        super().__init__(d, allq)
        self.has = {c: sum(k == c for _, k in self.ep) for c in CONDS}
        self.want = {c: sum(bool(q["added"]) or not FILLED[c] for q in self.qs) for c in CONDS}
        self.missing = {q["qid"]: MISSING[q["cat"]] for q in self.qs}
        self.left = {c: sum(1 for (q, k), r in self.ep.items() if k == c and not r["rule"] and not r["unknown"] and (q, k) not in self.yes)
                     for c in CONDS}

    def whole(self, c):
        return self.has[c] == self.want[c] and not self.left[c]

    def score(self, qid, cond, how="ok"):
        """how = theirs: the measure of Cognition on Graph: one of the two texts contains the other, blanks and case aside.
        how = (base, shown, share): the score (share: 1) where every missing fact was shown under the condition base, or, with
        shown False, where one was not; 0 elsewhere."""
        if isinstance(how, tuple):
            r = self.ep.get((qid, how[0]))
            if r is None:
                return np.nan
            here = all(r["saw"][i] is not None for i in self.missing[qid]) == how[1]
            return here * (1.0 if how[2] else self.score(qid, cond))
        if how != "theirs":
            return super().score(qid, cond, how)
        r = self.ep.get((qid, cond))
        if r is None:
            return np.nan
        p, g = (s.strip().replace(" ", "").lower() for s in (r["prediction"], self.gold[qid]))
        return float(bool(p) and not r["unknown"] and (p in g or g in p))

    def apart(self, c):
        """The questions on which the judge and that measure disagree: (contains but judged wrong, judged right only)."""
        e = [(q, self.score(q, c, "theirs") - self.score(q, c)) for q, k in self.ep if k == c]
        return [q for q, x in e if x > 0], [q for q, x in e if x < 0]


def load(data, runs, models):
    allq = read_jsonl(os.path.join(data, "questions.jsonl"))
    size = Counter(q["cat"] for q in allq)
    w = {"all": {c: size[c] for c in CATS}, "gaps": {c: size[c] for c in GAPS}, **{c: {c: 1} for c in CATS}}
    w = {k: {c: n / sum(v.values()) for c, n in v.items()} for k, v in w.items()}
    return [R(os.path.join(runs, m), allq) for m in models if os.path.exists(os.path.join(runs, m, "run.json"))], w


def tables(rs, w, conds, diffs, L, note=""):
    """Right answers and differences over the runs that have all of these conditions."""
    rs = [r for r in rs if all(r.whole(c) for c in conds)]
    if not rs:
        return None
    report.CONDS[:] = conds
    S, T = Set(rs, rs[0].qs, w), Set(rs, rs[0].qs, w, "theirs")
    every, names = range(len(rs)), [r.name for r in rs]
    cols = [*CATS, "gaps", "all"]
    show = lambda c, x, i: "-" if x == "all" and FILLED[c] else fmt(S.mean(x, c, i))
    L += [f"Right answers (%), {len(rs)} models{note}.", ""]
    L += table(["condition", "model", *cols], [[c, "**mean**" if i is None else names[i], *(show(c, x, i) for x in cols)]
                                               for c in conds for i in ([None, *every] if c not in ("s0", "2bf") else [None])])
    L += ["Differences (points). by containment: an answer counts when it contains the reference or the reverse, the measure of "
          "Cognition on Graph, without a judge.", ""]
    L += table(["", "questions", "mean of the models", *names, "by containment"],
               [[f"{x} - {y}", on, ci(S.diff(x, y, on)), *(ci(S.diff(x, y, on, [i])) for i in every), ci(T.diff(x, y, on))]
                for x, y, on in diffs])
    return S


def lost(rs, w, pairs, L):
    """filled - as it is, split by whether the text of every missing fact was shown in the run on the KB as it is."""
    names, rows = [r.name for r in rs], []
    for full, base in pairs:
        report.CONDS[:] = [base, full]
        for shown, what in ((False, "a missing fact was never shown"), (True, "every missing fact was shown")):
            S, share = (Set(rs, rs[0].qs, w, (base, shown, x)) for x in (False, True))
            part, right = share.mean("gaps", base), S.mean("gaps", base)
            rows.append([base, what, f"{part:.0f}%", f"{100 * right / part:.0f}%" if part else "-", ci(S.diff(full, base, "gaps")),
                         *(ci(S.diff(full, base, "gaps", [i])) for i in range(len(rs)))])
    L += ["Where the points of the gap questions are lost: filled - as it is, in two parts that add up to the whole. shown: the sentence "
          "of the passage that states the fact stood in a prompt.", ""]
    L += table(["condition", "in the run on the KB as it is", "of the questions", "right there", "points lost there", *names], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--methods", default=",".join(hosts.CONDITIONS), help="with --try: what was tried")
    a = ap.parse_args()
    benches, L, better = [], [], []
    for b in a.bench:
        name, _, rest = b.partition("=")
        data, _, runs = rest.partition(":")
        if os.path.exists(os.path.join(data, "questions.jsonl")):
            benches.append((name, *load(data, runs, a.models)))
    if a.gate:
        for name, rs, w in benches:
            rs = [r for r in rs if r.whole("2b") and r.whole("s0b")]
            if len(rs) < len(a.models):
                print(f"[gate] {name}: only {len(rs)} of {len(a.models)} models are complete")
                raise SystemExit(5)
            report.CONDS[:] = ["s0b", "2b"]
            d = Set(rs, rs[0].qs, w).diff("2b", "s0b", "all")
            print(f"[gate] {name}: 2b - s0b on all questions {ci(d)}")
            better.append(d[1] > 0)
        if not any(better):
            print("[gate] STOP: the KB does not help the agent that sees it in every step, in neither benchmark")
            raise SystemExit(4)
        print("[gate] the KB helps; the methods are run")
        return
    if a.small:
        bad = []
        for r in (r for _, rs, _ in benches for r in rs):
            for c in a.methods.split(","):
                e = [v for (_, k), v in r.ep.items() if k == c]
                stopped, failed = sum(bool(v["host"]["error"]) for v in e), sum(v["finish"] == "format" for v in e)
                print(f"[try] {c}: {len(e)} of {r.want[c]} questions, {stopped} stopped by an error, {failed} ended by a step that "
                      f"failed, {sum(r.score(q, k) for q, k in r.ep if k == c):.0f} right; per question "
                      f"{np.mean([v['turns'] for v in e] or [0]):.1f} model calls, {np.mean([v['format_errors'] for v in e] or [0]):.1f} asked "
                      f"again, {np.mean([v['host']['prompt_tokens'] + v['host']['completion_tokens'] for v in e] or [0]):,.0f} tokens")
                if len(e) < r.want[c] or stopped > len(e) / 4 or failed > len(e) / 2:
                    bad.append(c)
        if bad or not benches or not benches[0][1]:
            print(f"[try] STOP: {', '.join(bad) or 'no records'}")
            raise SystemExit(6)
        return
    for name, rs, w in benches:
        if not rs:
            continue
        n = Counter(q["cat"] for q in rs[0].qs)
        L += [f"# {name}: {len(rs[0].qs)} questions of the {rs[0].cfg['split']} half ({', '.join(f'{c} {n[c]}' for c in CATS)})", "",
              "## Records", "",
              "ended by: a sure answer / the last turn / a step that failed. stopped: an error in the method's code, counted as a "
              "wrong answer. asked again: prompts whose answer could not be read, per question. fact 1 / 2 read: the sentence that "
              "states the fact was shown to the model. no room: questions with a prompt that did not fit / with an answer that was "
              "cut off. scored apart: the answer contains the reference but the judge says no / the "
              "judge says yes and neither contains the other. The methods answer in sentences: a judge that is harder on sentences "
              "would show in the first number.", ""]
        rows, marks = [], []
        for r in rs:
            for c in CONDS:
                e = [v for (_, k), v in r.ep.items() if k == c]
                if not e or c in ("s0", "2bf") and r is not rs[0]:
                    continue
                m, f = lambda g: float(np.mean([g(v) for v in e])), Counter(v["finish"] for v in e)
                h = "host" in e[0]
                stopped = 100 * m(lambda v: bool(v["host"]["error"])) if h else 0
                failed = 100 * (f["format"] + f["context"]) / len(e)
                rows.append([r.name, c, f"{r.has[c]} of {r.want[c]}" + (f", {r.left[c]} not judged" if r.left[c] else ""),
                             f"{100 * f['answer'] / len(e):.0f} / {100 * f['budget'] / len(e):.0f} / {failed:.0f}%",
                             f"{stopped:.1f}%" if h else "-", f"{m(lambda v: v['turns']):.1f}",
                             f"{m(lambda v: v['host']['prompt_tokens'] + v['host']['completion_tokens']):,.0f}" if h else "-",
                             f"{m(lambda v: v['format_errors']):.2f}", f"{100 * m(lambda v: v['unknown']):.0f}%",
                             *(f"{100 * m(lambda v: v['saw'][i] is not None):.0f}%" for i in (0, 1)),
                             " / ".join(f"{100 * m(lambda v: v['host'][x] > 0):.0f}%" for x in ("too_long", "cut")) if h else "-",
                             " / ".join(f"{100 * len(x) / len(e):.0f}%" for x in r.apart(c))])
                if r.has[c] < r.want[c] or r.left[c]:
                    marks.append(f"{r.name} {c}: NOT COMPLETE")
                if h and (stopped > STOPPED or c.startswith("cog") and failed > FAILED_STEP):
                    marks.append(f"{r.name} {c}: failed steps {failed:.0f}%, stopped {stopped:.1f}%: not to be read")
        L += table(["model", "condition", "questions", "ended by", "stopped", "model calls", "tokens", "asked again", "unknown",
                    "fact 1 read", "fact 2 read", "no room", "scored apart"], rows)
        L += [*(f"**{x}**" for x in marks), ""] if marks else []
        L += ["## The control: 2b without the KB", ""]
        if not tables(rs, w, ["s0", "s0b", "2b", "2bf"], CONTROL, L):
            L += ["not complete yet", ""]
        L += ["## The published methods", ""]
        there = [c for c in CONDS if any(r.whole(c) for r in rs)]
        if not set(there) & set(hosts.CONDITIONS) or \
                not tables(rs, w, there, [d for d in METHODS if d[0] in there and d[1] in there], L):
            L += ["not complete yet", ""]
            continue
        lost([r for r in rs if all(r.whole(c) for c in there)], w, [p for p in PAIRS if set(p) <= set(there)], L)
        if name != "hotpot":                           # nobody reads single questions there: it is kept for the final test
            r, text = rs[-1], {q["qid"]: q["question"] for q in rs[-1].qs}
            some = [(c, q) for c in ("2b", "tog2", "cog") if c in there for q in r.apart(c)[0][:6]]
            if some:
                L += [f"{r.name}, answers that contain the reference and that the judge calls wrong, the first of each condition:", "",
                      *(f"- {c}: {text[q]} | {r.gold[q]} | {r.ep[q, c]['prediction'][:200]}" for c, q in some), ""]
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
