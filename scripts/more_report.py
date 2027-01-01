"""The tables of more.sh: do the findings hold on MuSiQue too, at which share of damaged facts does the KB stop paying off, and does a
missing fact cost less than a wrong one on every type of question?

python scripts/more_report.py --bench musique=data_musique:runs_more/musique popqa=data_popqa:runs_more/popqa:runs_onehop/popqa \
    2wiki_all=data_all:runs_more/2wiki_all:runs_wrong_all/2wiki_all --levels 40,60,20 --models qwen3-14b qwen3-32b --out runs_more/report_more.md
--bench  name=data folder:runs folder[:a second runs folder, which is only read]. A set's answers in one world come from the first folder
         that has all of them
--brief  the first tables and the readings (after each model)
--try    after a small try: is every condition there? Exit code 6 when not
--there SET WORLD MODEL CONDITIONS   does the second folder have all these answers, judged? Exit code 0 when it has
Worlds: p00 the KB as it is; p20, p40, p60 that share of its facts deleted; w20, w40, w60 stated wrongly. An answer is right when it is
one of the right answers (rule) or when the judge model says so. Intervals: 95 %, questions resampled, the same questions in every world.

AFFECTED questions: the KB as it is states what the question needs, and in the world at hand no right object is left for the fact (MuSiQue:
for one of its two facts). Deleted: letter 0, wrong: letter x of scripts/onehop_facts.py and scripts/twofact_facts.py.
  shown     the agent opened the entry that has the wrong value (MuSiQue: of the first of its facts that is wrong)
  followed  its answer is not right, and it went on from the wrong value. One fact: the answer names it. MuSiQue, first fact: it looked
            up a wrong bridge or gave an answer the KB has for one; second fact: it gave the wrong value as the answer
  passage   it was shown a passage that names the fact's subject and a right object
2wiki_all, hotpot_all: every question of a development half, whatever its type. Nobody wrote down which facts such a question needs, so there
are no affected questions: right answers and searches only, at 40 %.
The readings N1 to N6 were fixed before the first run (README, "MuSiQue, and more damage").
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from gaps.kg import MAX_ENTRIES  # noqa: E402
from gaps.text import same_answer_by_rule, strip_paren  # noqa: E402
from onehop_report import names_it, read  # noqa: E402
from report import ci, fmt, table  # noqa: E402

TITLES = {"musique": "MuSiQue, two facts", "popqa": "PopQA", "simpleq": "SimpleQuestions"}
EVERY = {"2wiki_all": "2WikiMultiHopQA, every type of question", "hotpot_all": "HotpotQA, every question"}
NAMES = {"2n": "KB and search, two tools (2n)", "2b": "both in every step (2b)", "s0n": "search only, as 2n (s0n)", "s0b": "passages only, as 2b (s0b)",
         "cb": "no tools"}
PAIRS = (("2n", "s0n"), ("2b", "s0b"))       # an agent and the same one without the KB
DECIDE = ("qwen3-14b", "qwen3-32b")
READ, FAR = 40, 60                           # the levels of N1 to N4 and of N5
B, KEEP = 2000, 40


class Set:
    """The records of one set of questions: (model, world) -> (question, condition) -> record."""

    def __init__(self, name, data, folder, second, levels, models):
        self.name, self.two, self.levels = name, name == "musique", sorted(levels)
        self.worlds = ["p00"] + [f"{k}{v:02d}" for v in self.levels for k in "pw"]
        self.letters, self.bad, files = {}, {}, {}
        for v in self.levels:
            f = json.load(open(os.path.join(folder, "facts.json" if self.two else f"facts_{v}.json"), encoding="utf-8"))
            files[v] = f
            for w in (f"p{v:02d}", f"w{v:02d}"):
                self.letters[w] = {q: h[w] for q, h in f["has"].items()}
            w = f"w{v:02d}"
            self.bad[w] = {q: x[w] for q, x in f["w"].items() if w in x} if self.two else \
                {q: x for q, x in f["wrong"].items() if f["has"][q][w] in ("x", "b")}
        f = files[self.levels[0]]
        self.f, self.qids = f, list(f["has"])
        if any(list(g["has"]) != self.qids for g in files.values()):
            sys.exit(f"[more] {folder}: the files with the facts are not about the same questions")
        self.hit = {w: np.array([("x" if w[0] == "w" else "0") in h[q] for q in self.qids]) for w, h in self.letters.items()}
        self.fill(data, folder, second, models)

    def fill(self, data, folder, second, models):
        f = self.f
        self.qs = {q["qid"]: q for q in read(os.path.join(data, "questions.jsonl")) if q["qid"] in f["has"]}
        self.want = {"seed": f["sample_seed"], "questions": f["questions"], "split": f["split"], "flat": True}
        self.ep, self.yes, self.source, self.models = {}, {}, {}, []
        for m in models:
            for w in self.worlds + (["on:p00", f"on:w{READ:02d}"] if self.two else []):
                got = [self.load(d, m, w.split(":")[-1], own) for d, own in self.places(folder, second, w, m)]
                got = [g for g in got if g and g[0]]
                if got:
                    self.ep[m, w], self.yes[m, w], self.source[m, w] = max(got, key=lambda g: len(g[0]))
                    if m not in self.models:
                        self.models.append(m)
        self.draws = np.random.default_rng(0).integers(0, len(self.qids), (B, len(self.qids)))

    def places(self, folder, second, w, m):
        if w.startswith("on:"):                            # with thinking: a folder beside it
            return [(os.path.join(folder + "_on", w[3:], m), True)]
        return [(os.path.join(folder, w, m), True)] + ([(os.path.join(second, w, m), False)] if second else [])

    def load(self, d, m, w, own):
        """(records, judgements, folder), or None when the folder is not there or, for one that is only read, was made with other settings."""
        if not os.path.exists(os.path.join(d, "run.json")):
            return None
        cfg = json.load(open(os.path.join(d, "run.json")))
        v = int(w[1:])
        want = {**self.want, "drop": v if w[0] == "p" else 0, "wrong": (v or None) if w[0] == "w" else None,
                **({"wrong_seed": self.f["wrong_seed"]} if w[0] == "w" else {"drop_seed": self.f["drop_seed"]})}
        if {k: cfg.get(k) for k in want} != want:
            if own:
                sys.exit(f"[more] {d} was not made with the settings of the files with the facts\n  there {cfg}\n  here  {want}")
            print(f"[more] {d}: made with other settings, not read")
            return None
        recs = [r for n in ("episodes.jsonl", "closed.jsonl") for r in read(os.path.join(d, n)) if r["qid"] in self.qs]
        return ({(r["qid"], r["cond"]): r for r in recs}, {(r["qid"], r["cond"]): r["yes"] for r in read(os.path.join(d, "judge.jsonl"))}, d)

    def per(self, m, w, cond, of):
        """of(record, was it right?) for every question, nan without a record."""
        ep, yes = self.ep.get((m, w), {}), self.yes.get((m, w), {})
        out = np.full(len(self.qids), np.nan)
        for i, q in enumerate(self.qids):
            r = ep.get((q, cond))
            if r is not None:
                out[i] = of(r, bool(r["rule"] or yes.get((q, cond), False)))
        return out

    def right(self, m, w, cond):
        return self.per(m, w, cond, lambda r, ok: ok)

    def rule(self, m, w, cond):
        return self.per(m, w, cond, lambda r, ok: r["rule"])

    def unknown(self, m, w, cond):
        return self.per(m, w, cond, lambda r, ok: r["unknown"] and not ok)

    def searched(self, m, w, cond, count=False):
        n = lambda r: sum(s in ("search", "find") for s in r.get("steps", []))
        return self.per(m, w, cond, lambda r, ok: n(r) if count else n(r) > 0)

    def place(self, qid, w):
        """Which of the question's facts is looked at in a world with wrong facts: the first that has only a wrong value."""
        return self.letters[w.split(":")[-1]][qid].find("x")

    def opened(self, r):
        return [set((x.get("ids") or [])[:MAX_ENTRIES]) for x in r.get("lookups", []) if x.get("how") == "exact"]

    def shown(self, m, w, cond):
        def one(r, ok):
            i = self.place(r["qid"], w)
            q = self.qs[r["qid"]]
            return i >= 0 and any(q["s" if not self.two else "xd"[i]]["id"] in ids for ids in self.opened(r))
        return self.per(m, w, cond, one)

    def passage(self, m, w, cond):
        def one(r, ok):
            i = self.place(r["qid"], w)
            return i >= 0 and bool(r.get("saw")) and r["saw"][i] is not None
        return self.per(m, w, cond, one)

    def followed(self, m, w, cond):
        bad = self.bad[w.split(":")[-1]]
        forms = lambda ts: sorted({f for t in ts for f in (t, strip_paren(t)) if f})

        def one(r, ok):
            i = self.place(r["qid"], w)
            if i < 0 or ok:
                return False
            x = bad[r["qid"]]
            if not self.two:
                return names_it(r["prediction"], forms(x))
            x = x[str(i + 1)]
            if i == 1:
                return same_answer_by_rule(r["prediction"], forms(x["titles"]))
            return any(set(x["ids"]) & ids for ids in self.opened(r)) or same_answer_by_rule(r["prediction"], forms(x["answers"]))
        return self.per(m, w, cond, one)

    def mean(self, v, where=None):
        v = v if where is None else v[where]
        return None if not len(v) or np.isnan(v).all() else float(100 * np.nanmean(v))

    def diff(self, x, y, where=None):
        """Mean of x - y in points on the questions that have both, with its interval."""
        d = 100 * (x - y)
        if where is not None:
            d = np.where(where, d, np.nan)
        if np.isnan(d).all():
            return None
        seen = ~np.isnan(d)
        n = seen[self.draws].sum(1)
        boot = np.where(seen, d, 0)[self.draws].sum(1)[n > 0] / n[n > 0]
        return float(d[seen].mean()), *np.percentile(boot, [2.5, 97.5])

    def conds(self, m, w):
        have = {c for _, c in self.ep.get((m, w), {})}
        return [c for c in NAMES if c in have]

    def worth(self, m, w, c):
        """The agent with the KB of that world minus the same agent without a KB."""
        return self.diff(self.right(m, w, c), self.right(m, "p00", dict(PAIRS)[c]))

    def left(self, m, w, cond):
        """(records that are missing, answers that are not judged)"""
        recs = [r for (q, c), r in self.ep.get((m, w), {}).items() if c == cond]
        return len(self.qids) - len(recs), sum(not r["rule"] and not r["unknown"] and (r["qid"], cond) not in self.yes[m, w] for r in recs)


class Whole(Set):
    """Every question of a development half at one share, with the files of scripts/drop_facts.py."""

    def __init__(self, name, data, folder, second, models, wrong_seed):
        f = json.load(open(os.path.join(folder, "facts.json"), encoding="utf-8"))
        self.name, self.two, self.levels, self.worlds = name, False, [READ], ["p00", f"p{READ:02d}", f"w{READ:02d}"]
        self.f, self.qids, self.letters, self.bad, self.hit = {**f, "drop_seed": f["seed"], "wrong_seed": wrong_seed}, list(f["has"]), {}, {}, {}
        self.fill(data, folder, second, models)
        self.group = np.array([self.qs[q].get("group") or self.qs[q].get("type") or "" for q in self.qids])


def crossing(levels, worth):
    """The share of the KB at which an agent with it is no better than without it, on straight lines between the shares that were run."""
    at = [(v, x) for v, x in zip(levels, worth) if x is not None]
    if len(at) < 2 or at[0][0] != 0:
        return "-"
    if at[0][1] <= 0:
        return "at 0 %"
    for (v0, x0), (v1, x1) in zip(at, at[1:]):
        if x1 <= 0:
            return f"{v0 + (v1 - v0) * x0 / (x0 - x1):.0f} %"
    return f"above {at[-1][0]} %"


def readings(s, m):
    """N1 to N4 on MuSiQue, N5 on every set: the numbers, None where the records are not there."""
    out, p, w = {}, f"p{READ:02d}", f"w{READ:02d}"
    if s.two and READ in s.levels:
        base = s.searched(m, "p00", "2n")
        up = {k: s.diff(s.searched(m, k, "2n"), base, s.hit[k]) for k in (p, w)}
        out["N1"] = None if None in up.values() else up[p][0] - up[w][0]
        seen = s.hit[w] & (s.shown(m, w, "2n") == 1)
        out["N2"] = s.mean(s.followed(m, w, "2n"), seen)
        both = s.hit[w] & (s.shown(m, w, "2b") == 1) & (s.passage(m, w, "2b") == 1)
        out["N3"] = s.mean(s.followed(m, w, "2b"), both)
        out["N4"] = s.diff(s.right(m, p, "2b"), s.right(m, w, "2b"))
        out["n"] = {"N1": (int(s.hit[p].sum()), int(s.hit[w].sum())), "N2": int(seen.sum()), "N3": int(both.sum())}
    if FAR in s.levels:
        out["N5"] = {(c, k): s.worth(m, f"{k}{FAR:02d}", c) for c, _ in PAIRS for k in "wp"}
    return out


LINES = {"N1": (20, 10), "N2": (50, 25), "N3": (25, 10), "N4": (5, 2)}


def word(k, v):
    if v is None:
        return "-"
    hi, lo = LINES[k]
    if k == "N4":
        return "stands" if v[0] >= hi and v[1] > 0 else "does not" if v[0] < lo else "between"
    return "stands" if v >= hi else "does not" if v < lo else "between"


def every_type(wholes):
    """N6 and the tables of the sets with every type of question."""
    L, d, w = [], f"p{READ:02d}", f"w{READ:02d}"
    for s in wholes:
        L += [f"# {EVERY[s.name]}: {len(s.qids):,} questions, the benchmark's own passages, {READ} % of the KB's facts", "", "Right answers (%), and differences (points):", ""]
        rows = []
        for m in s.models:
            for c, t in PAIRS:
                v = {x: s.right(m, x, c) for x in s.worlds}
                if all(np.isnan(x).all() for x in v.values()):
                    continue
                rows.append([m, NAMES[c], fmt(s.mean(s.right(m, "p00", "cb"))), fmt(s.mean(s.right(m, "p00", t))), *(fmt(s.mean(v[x])) for x in ("p00", d, w)),
                             *(ci(s.worth(m, x, c)) for x in ("p00", d, w)), ci(s.diff(v[w], v[d]))])
        L += table(["model", "agent", "no tools", "the same agent without the KB", "the KB as it is", "deleted", "wrong", "as it is - no KB", "deleted - no KB", "wrong - no KB",
                    "wrong - deleted"], rows)
        L += ["Searched at all (%) / searches a question / \"unknown\" (%):", ""]
        per = lambda v: "-" if np.isnan(v).all() else f"{np.nanmean(v):.2f}"
        L += table(["model", "agent", "the KB as it is", "deleted", "wrong", "more questions with a search: deleted - as it is", "wrong - as it is"],
                   [[m, NAMES[c], *(f"{fmt(s.mean(s.searched(m, x, c)))} / {per(s.searched(m, x, c, True))} / {fmt(s.mean(s.unknown(m, x, c)))}" for x in ("p00", d, w)),
                     *(ci(s.diff(s.searched(m, x, c), s.searched(m, "p00", c))) for x in (d, w))] for m in s.models for c in ("s0n", "2n", "s0b", "2b")])
        L += ["By the type of the question, right (%; in brackets: questions):", ""]
        L += table(["model", "agent", "type", "the same agent without the KB", "the KB as it is", "deleted", "wrong", "wrong - deleted"],
                   [[m, c, f"{g} ({int((s.group == g).sum())})", fmt(s.mean(s.right(m, "p00", t), s.group == g)), *(fmt(s.mean(s.right(m, x, c), s.group == g)) for x in ("p00", d, w)),
                     ci(s.diff(s.right(m, w, c), s.right(m, d, c), s.group == g))] for m in s.models for c, t in PAIRS for g in sorted(set(s.group))])
    s = next((s for s in wholes if s.name == "2wiki_all"), None)
    if s:
        more = [s.diff(s.right(m, w, c), s.right(m, d, c)) for m in DECIDE if m in s.models for c, _ in PAIRS]
        worth = [s.worth(m, d, c) for m in DECIDE if m in s.models for c, _ in PAIRS]
        say = lambda vs, ok: "open" if len(vs) < 4 or None in vs else f"in {sum(map(ok, vs))} of 4 cells" + (": stands" if all(map(ok, vs)) else ": not in all")
        L += [f"N6, 2WikiMultiHopQA, every type, {READ} %, {' and '.join(DECIDE)}, both agents. A wrong fact costs more than a missing one (wrong - deleted below zero with its interval): "
              + say(more, lambda v: v[2] < 0) + f". The KB with {READ} % deleted is still worth having (over no KB with its interval): " + say(worth, lambda v: v[1] > 0) + ".", ""]
    return L


def decide(sets, models):
    L, two = [], next((s for s in sets if s.two), None)
    if two and two.models:
        got = {m: readings(two, m) for m in two.models}
        what = {"N1": f"2n: searching at all, the rise when the fact is gone minus the rise when it is wrong, {READ} %, points",
                "N2": f"2n: followed the wrong value it was shown, {READ} % wrong, %",
                "N3": f"2b: followed, the wrong value and a passage with the right one both shown, {READ} % wrong, %",
                "N4": f"2b: right answers, {READ} % deleted minus {READ} % wrong, points"}
        rows = []
        for k, t in what.items():
            cells = []
            for m in two.models:
                v = got[m].get(k)
                n = got[m].get("n", {}).get(k)
                cells += ["-" if v is None else ci(v) if k == "N4" else f"{v:.1f}" + (f" ({' / '.join(map(str, n)) if isinstance(n, tuple) else n})" if n else ""), word(k, v)]
            words = {word(k, got[m].get(k)) if m in got else "-" for m in DECIDE}
            rows.append([k, t, *cells, "open" if "-" in words else words.pop() if len(words) == 1 else "the two models differ"])
        L += ["MuSiQue (in brackets: questions):", ""] + table(["", "what", *(x for m in two.models for x in (m, "")), "together"], rows)
    cells = {(c, k): [] for c, _ in PAIRS for k in "wp"}
    for s in sets:
        for m in DECIDE:
            r = readings(s, m).get("N5") if m in s.models else None
            for key, v in (r or {}).items():
                if v is not None:
                    cells[key].append(v)
    need = len(TITLES) * len(DECIDE)                       # all three sets, or nothing is said
    rows = []
    for (c, k), vs in cells.items():
        low, high = sum(v[2] < 0 for v in vs), sum(v[1] > 0 for v in vs)
        n = low if k == "w" else high
        say = "open" if len(vs) < need else ("worse than none" if k == "w" else "still worth having") if n >= need - 1 else \
            ("not worse than none everywhere" if k == "w" else "not worth having everywhere")
        rows.append([c, f"{FAR} % {'wrong' if k == 'w' else 'deleted'}", str(low), str(len(vs) - low - high), str(high), f"{len(vs)} of {need}", say])
    L += [f"N5, the KB with {FAR} % of its facts damaged against no KB, {' and '.join(DECIDE)} on the {len(TITLES)} sets (an interval below, over or above zero):", ""]
    L += table(["agent", "the KB", "worse than none", "no difference", "better than none", "cells", "together"], rows)
    return L


def report(sets, brief):
    if not sets:
        return []
    L, lv = [], sets[0].levels
    pc = [f"{v} % deleted" for v in lv] + [f"{v} % wrong" for v in lv]
    ws = [f"p{v:02d}" for v in lv] + [f"w{v:02d}" for v in lv]
    for s in sets:
        n = len(s.qids)
        st = "states both facts of each" if s.two else f"states the fact of {100 * np.mean([x == 'in' for x in s.f['state'].values()]):.1f} %"
        L += [f"# {TITLES.get(s.name, s.name)}: {n:,} questions, passages: all of Wikipedia (2018)", "",
              f"The KB as it is {st}. Questions of which no right object is left for a fact: " +
              ", ".join(f"{t} {int(s.hit[w].sum())}" for w, t in zip(ws, pc)) + ".", "", "Right answers (%), all questions:", ""]
        rows = []
        for m in s.models:
            for c, t in PAIRS:
                if s.mean(s.right(m, "p00", c)) is None:
                    continue
                rows.append([m, NAMES[c], fmt(s.mean(s.right(m, "p00", "cb"))), fmt(s.mean(s.right(m, "p00", t))), *(fmt(s.mean(s.right(m, w, c))) for w in ["p00", *ws])])
        L += table(["model", "agent", "no tools", "the same agent without the KB", "the KB as it is", *pc], rows)
        L += ["What the KB is worth: the agent with it minus the same agent without it (points):", ""]
        rows = []
        for m in s.models:
            for c, _ in PAIRS:
                if s.mean(s.right(m, "p00", c)) is None:
                    continue
                v = {w: s.worth(m, w, c) for w in ["p00", *ws]}
                line = lambda k: crossing([0, *lv], [None if v[x] is None else v[x][0] for x in ["p00", *(f"{k}{i:02d}" for i in lv)]])
                rows.append([m, c, *(ci(v[w]) for w in ["p00", *ws]), line("p"), line("w")])
        L += table(["model", "agent", "as it is", *pc, "nothing left at, deleted", "nothing left at, wrong"], rows)
        L += ["The same share deleted or stated wrongly: wrong minus deleted (points; below zero: an error costs more than a gap):", ""]
        L += table(["model", "agent", *(f"{v} %" for v in lv)],
                   [[m, c, *(ci(s.diff(s.right(m, f"w{v:02d}", c), s.right(m, f"p{v:02d}", c))) for v in lv)] for m in s.models for c, _ in PAIRS
                    if s.mean(s.right(m, "p00", c)) is not None])
        if brief:
            continue
        L += ["Does the agent with two tools (2n) look in the passages? The affected questions: searched at all (%), with the KB as it is and now:", ""]
        rows = []
        for m in s.models:
            base = s.searched(m, "p00", "2n")
            for w, t in zip(ws, pc):
                now, h = s.searched(m, w, "2n"), s.hit[w]
                if s.mean(now, h) is None or s.mean(base, h) is None:
                    continue
                rows.append([m, t, str(int(h.sum())), fmt(s.mean(base, h)), fmt(s.mean(now, h)), ci(s.diff(now, base, h)), fmt(s.mean(s.right(m, w, "2n"), h)),
                             fmt(s.mean(s.unknown(m, w, "2n"), h)), fmt(s.mean(base)), fmt(s.mean(now))])
        L += table(["model", "the KB", "questions", "the KB as it is", "now", "rise", "right now", "unknown now", "all questions, as it is", "all questions, now"], rows)
        L += ["A wrong value and nothing right beside it: what the agent does (% of those questions; in brackets: questions):", ""]
        rows = []
        for m in s.models:
            for c, _ in PAIRS:
                for v in lv:
                    w = f"w{v:02d}"
                    h, seen, pas = s.hit[w], s.shown(m, w, c) == 1, s.passage(m, w, c) == 1
                    fol, ok = s.followed(m, w, c), s.right(m, w, c)
                    if s.mean(fol, h) is None:
                        continue
                    k = lambda x, where: "-" if s.mean(x, where) is None else f"{s.mean(x, where):.1f} ({int(where.sum())})"
                    rows.append([m, c, f"{v} %", k(ok, h), k(s.unknown(m, w, c), h), k(fol, h), k(fol, h & seen), k(fol, h & seen & pas), k(ok, h & seen & pas),
                                 k(s.unknown(m, w, c), h & seen & pas)])
        L += table(["model", "agent", "wrong", "right", "unknown", "followed", "followed, the entry shown", "followed, entry and right passage shown",
                    "right, both shown", "unknown, both shown"], rows)
        rows = []
        for m in s.models:
            w0, w1 = "p00", f"w{READ:02d}"
            if not s.two or (m, "on:" + w1) not in s.ep or READ not in lv:
                continue
            for lab, x in (("off", ""), ("on", "on:")):
                h, seen, pas = s.hit[w1], s.shown(m, x + w1, "2b") == 1, s.passage(m, x + w1, "2b") == 1
                both = h & seen & pas
                rows.append([m, lab, fmt(s.mean(s.right(m, x + w0, "2b"))), fmt(s.mean(s.right(m, x + w1, "2b"))), fmt(s.mean(s.unknown(m, x + w0, "2b"))),
                             fmt(s.mean(s.unknown(m, x + w1, "2b"))), f"{fmt(s.mean(s.followed(m, x + w1, '2b'), both))} ({int(both.sum())})"])
        if rows:
            L += [f"2b with Qwen3's thinking off and on (%), {READ} % stated wrongly:", ""]
            L += table(["model", "thinking", "right, the KB as it is", f"right, {READ} % wrong", "unknown, as it is", f"unknown, {READ} % wrong",
                        "followed, entry and right passage shown (questions)"], rows)
        L += ["Right by rule alone (%):", ""]
        L += table(["model", "agent", "the same agent without the KB", "the KB as it is", *pc],
                   [[m, c, fmt(s.mean(s.rule(m, "p00", t))), *(fmt(s.mean(s.rule(m, w, c))) for w in ["p00", *ws])] for m in s.models for c, t in PAIRS
                    if s.mean(s.right(m, "p00", c)) is not None])
        L += ['"unknown" (%) / searches a question, all questions:', ""]
        per = lambda v: "-" if np.isnan(v).all() else f"{np.nanmean(v):.2f}"
        L += table(["model", "agent", "the KB as it is", *pc],
                   [[m, NAMES[c], *(f"{fmt(s.mean(s.unknown(m, w, c)))} / {per(s.searched(m, w, c, True))}" for w in ["p00", *ws])] for m in s.models for c in ("s0n", "2n", "s0b", "2b")
                    if s.mean(s.right(m, "p00", c)) is not None])
    return L


def missing(sets):
    L, bad, none = [], [], []
    for s in sets:
        for m in s.models:
            for w in s.worlds:
                if (m, w) not in s.ep:
                    none.append(f"{s.name} {w} {m}")
                    continue
                for c in (("s0n", "s0b", "2n", "2b") if w == "p00" else ("2n", "2b")):
                    miss, unread = s.left(m, w, c)
                    if miss or unread:
                        bad.append(f"{s.name}, {m}, {w}, {c}: " + ", ".join(f"{k} {t}" for k, t in ((miss, "records missing"), (unread, "answers not judged")) if k))
    if bad:
        L += ["NOT COMPLETE, the numbers are not final:", "", *("- " + x for x in bad), ""]
    if none:
        L += ["Not run yet: " + "; ".join(none), ""]
    return L


def compact(sets, path):
    """Every record without its conversation, and whole conversations of the first affected questions of each condition."""
    part = f"{path}.{os.getpid()}.part"
    with gzip.open(part, "wt", encoding="utf-8") as g:
        for s in sets:
            g.write(json.dumps({"bench": s.name, "letters": s.letters, "bad": s.bad, "source": {f"{m}|{w}": d for (m, w), d in s.source.items()}}, ensure_ascii=False) + "\n")
            for (m, w), recs in s.ep.items():
                hit, kept = s.hit.get(w.split(":")[-1]), Counter()
                hit = set() if hit is None else {q for q, x in zip(s.qids, hit) if x}
                for (q, c), r in recs.items():
                    full = q in hit and kept[c] < KEEP
                    kept[c] += full
                    g.write(json.dumps({"bench": s.name, "world": w, "model": m, "yes": s.yes[m, w].get((q, c)), **{k: v for k, v in r.items() if full or k != "messages"}},
                                       ensure_ascii=False) + "\n")
    os.replace(part, path)
    print(f"[more] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--want", nargs="*", default=[], help="after a small try: world=conditions")
    ap.add_argument("--there", nargs=4, metavar=("SET", "WORLD", "MODEL", "CONDITIONS"))
    ap.add_argument("--wrong-seed", type=int, default=1)
    a = ap.parse_args()
    levels, specs = [int(x) for x in a.levels.replace(" ", ",").split(",") if x], {}
    for x in a.bench:
        name, where = x.split("=", 1)
        data, folder, *second = where.split(":")
        specs[name] = (data, folder, second[0] if second and second[0] else None)
    if a.there:
        name, world, model, conds = a.there
        data, folder, second = specs[name]
        if not second or not os.path.exists(os.path.join(second, world, model, "run.json")):
            raise SystemExit(1)
        s = Whole(name, data, folder, None, [], a.wrong_seed) if name in EVERY else Set(name, data, folder, None, levels, [])
        got = s.load(os.path.join(second, world, model), model, world, False)
        if not got:
            raise SystemExit(1)
        ep, yes, _ = got
        recs = [ep.get((q, c)) for q in s.qids for c in conds.split(",")]
        raise SystemExit(0 if all(r is not None and (r["rule"] or r["unknown"] or (r["qid"], r["cond"]) in yes) for r in recs) else 1)
    there = lambda name, spec: os.path.exists(os.path.join(spec[1], f"facts_{levels[0]}.json" if name in ("popqa", "simpleq") else "facts.json"))
    sets = [Set(name, *spec, levels, a.models) for name, spec in specs.items() if name in TITLES and there(name, spec)]
    wholes = [Whole(name, *spec, a.models, a.wrong_seed) for name, spec in specs.items() if name in EVERY and there(name, spec)]
    if a.small:
        bad = 0
        for s in sets + wholes:
            for m in a.models:
                for x in a.want:
                    w, conds = x.split("=", 1)
                    if w.startswith("on:") and not s.two or s in wholes and w not in s.worlds:
                        continue
                    for c in conds.split(","):
                        miss, unread = s.left(m, w, c) if (m, w) in s.ep else (len(s.qids), 0)
                        print(f"[more] try, {s.name}, {w}, {c}: {len(s.qids) - miss} of {len(s.qids)} records" + (f", {unread} not judged" if unread else ""))
                        bad += miss > 0 or unread > 0
        raise SystemExit(6 if bad or len(sets + wholes) < len(specs) else 0)
    sets, wholes = [s for s in sets if s.models], [s for s in wholes if s.models]
    if not sets + wholes:
        raise SystemExit("[more] no records yet")
    text = "\n".join(report(sets, a.brief) + every_type(wholes) + (["# The readings (fixed before the first run)", ""] + decide(sets, DECIDE) if sets else []) + missing(sets + wholes))
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact(sets + wholes, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_more.jsonl.gz"))


if __name__ == "__main__":
    main()
