"""The tables of council.sh: does it help to let the KB, the passages and the model itself agree on a fact before the KB's tool hands it
over? Reads the records of this job and, without writing them, those of the jobs before it.

python scripts/council_report.py --set 2wiki=data:dev:runs_drop/2wiki,runs_why/2wiki_think,runs_think/on,runs_council/off/2wiki,runs_council/on/2wiki \
    popqa=data_popqa:test:runs_onehop/popqa,runs_onehop_think/popqa,runs_council/off/popqa,runs_council/on/popqa \
    --checks runs_council/checks --models qwen3-14b qwen3-32b --first 300 --out runs_council/report_council.md
--has SET MODEL COND   only say whether the first questions have a judged answer of COND with thinking on, in both worlds. Exit code 3 when not
--try                  after a small try: is every record there, read by the judge, and were the witnesses heard? Exit code 6 when not

The worlds: p00 the KB as it is, w40 40 % of its facts stated wrongly. All on the first questions of each sample. An answer that the judge
has not read counts as missing. Intervals: 95 %, questions resampled. The readings, fixed before the first run (README, "The council"):
C1  2c minus 2b, both without thinking and told the same words, 40 % wrong. From +5 points, with an interval above zero, the council
    helps; under +2 it does not. With the KB as it is: from -2 it is free, under -5 it has a price
C2  go or stop. 2c (without thinking) against 2bg with thinking on, the best agent so far that is not told which source is right. Six
    cells, three sets and two models. Go: with 40 % wrong four cells or more at +3 or above and none at -3 or below, and with the KB as
    it is four cells or more at -2 or above. Anything else: stop
C3  the KB gets better by being used: of the facts the agents asked for, the share that is wrong in the KB (40 % wrong) and the share that
    is still wrong after the council. Up to half: it is repaired. With the KB as it is at most 3 % of the facts may be lost or replaced
C4  does it help an agent that thinks, too? 2cg minus 2bg, 40 % wrong: the first half of C2's rule
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from gaps.council import alike, verdict  # noqa: E402
from gaps.io import read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Wrong  # noqa: E402
from gaps.text import key  # noqa: E402
from onehop_report import read  # noqa: E402
from report import ci, table  # noqa: E402

TITLES = {"2wiki": "2WikiMultiHopQA", "popqa": "PopQA", "simpleq": "SimpleQuestions"}
NAMES = {"2n": "two tools (2n)", "2b": "KB and passages together (2b)", "2bg": "2b that has to answer (2bg)", "2c": "THE COUNCIL (2c)",
         "2cg": "the council, has to answer (2cg)", "2ct": "always the passages' word (2ct)", "2cv": "the majority of the three (2cv)",
         "2ch": "the council, hides and puts nothing in (2ch)"}
CELLS = (("2n", False), ("2b", False), ("2b", True), ("2bg", True), ("2c", False), ("2cg", True), ("2ct", False), ("2cv", False), ("2ch", False))
CONTROLS = ("2ct", "2cv", "2ch")
MINE, SAME_WORDS, STRONGEST, FIX = ("2c", False), ("2b", False), ("2bg", True), ("2b", True)
P, W, B, ENOUGH = "p00", "w40", 2000, 0.98


class Questions:
    """One set of questions and every record there is on its first questions."""

    def __init__(self, name, data, split, roots, first, seed, models):
        self.name, path = name, os.path.join(data, "questions.jsonl")
        self.sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        self.qids = [q["qid"] for q in sample(read_jsonl(path), split, first, seed, flat=True)]
        self.at, self.right, self.recs, self.hit = {q: i for i, q in enumerate(self.qids)}, {}, {}, None
        self.draws = np.random.default_rng(0).integers(0, len(self.qids), (B, len(self.qids)))
        for root in roots:
            for m in models:
                for w in (P, W):
                    d = os.path.join(root, w, m)
                    if os.path.exists(os.path.join(d, "run.json")):
                        self.add(d, m, w, split, seed)

    def add(self, d, m, w, split, seed):
        cfg = json.load(open(os.path.join(d, "run.json")))
        want = {"questions": self.sha, "split": split, "seed": seed, "flat": True, "topk": 3, "budget": 15, "corpus": "own"}
        if {k: cfg.get(k) for k in want} != want or bool(cfg.get("wrong")) != (w == W) or cfg.get("wrong", 40) != 40:
            sys.exit(f"[report] {d} was made on other questions or with other settings\n  there {cfg}\n  here  {want}")
        think = "+think" in cfg["prompts"]
        yes = {(r["qid"], r["cond"]): r["yes"] for r in read(os.path.join(d, "judge.jsonl")) if r["qid"] in self.at}
        new = {}
        for r in read(os.path.join(d, "episodes.jsonl")):
            if r["qid"] not in self.at or (r["cond"], think) not in CELLS:
                continue
            v, recs = new.setdefault(r["cond"], (np.full(len(self.qids), np.nan), {}))
            if r["rule"] or r["unknown"] or (r["qid"], r["cond"]) in yes:
                v[self.at[r["qid"]]] = bool(r["rule"] or yes.get((r["qid"], r["cond"]), False))
            recs[r["qid"]] = {k: r.get(k) for k in ("unknown", "steps", "turns", "council", "prediction")}
        for c, (v, recs) in new.items():
            k = m, w, c, think
            if k not in self.right or np.isnan(self.right[k]).sum() > np.isnan(v).sum():        # the folder that has more of them
                self.right[k], self.recs[k] = v, recs

    def there(self, m, cell):
        """Is the agent finished on these questions, in both worlds?"""
        return all((m, w, *cell) in self.right and np.mean(~np.isnan(self.right[(m, w, *cell)])) >= ENOUGH for w in (P, W))

    def diff(self, m, w, x, y):
        """x minus y in points on the questions that both have, with its interval."""
        return self.points(100 * (self.right[(m, w, *x)] - self.right[(m, w, *y)]))

    def side_by_side(self, m, w, x, y):
        """The right answers of both (%), on the same questions as diff."""
        a, b = self.right[(m, w, *x)], self.right[(m, w, *y)]
        ok = ~np.isnan(a) & ~np.isnan(b)
        return [pct(a[ok]), pct(b[ok])]

    def points(self, d):
        seen = ~np.isnan(d)
        n = seen[self.draws].sum(1)
        boot = np.where(seen, d, 0)[self.draws].sum(1)[n > 0] / n[n > 0]
        return float(d[seen].mean()), *np.percentile(boot, [2.5, 97.5])


def pct(v):
    return "-" if v is None or not len(v) or np.isnan(v).all() else f"{100 * np.nanmean(v):.1f}"


def wrong_facts(name, path):
    """The questions for which the KB of w40 states a wrong object in the place of a fact they need."""
    if not path or not os.path.exists(path):
        return None
    f = json.load(open(path, encoding="utf-8"))
    if "levels" in f:
        i = f["levels"].index(40)
        return {q for q, x in f["has"].items() if "x" in x[i]}
    return {q for q, x in f["has"].items() if x["w40"] == "x"}


def results(q, models):
    L, rows, more = [f"# {TITLES.get(q.name, q.name)}: the first {len(q.qids)} questions", ""], [], []
    for m in models:
        have = [c for c in CELLS if q.there(m, c)]
        if not have:
            continue
        ok = np.all([~np.isnan(q.right[(m, w, *c)]) for c in have for w in (P, W)], axis=0)
        for c in have:
            p, w = q.right[(m, P, *c)][ok], q.right[(m, W, *c)][ok]
            fall = q.points(np.where(ok, 100 * (q.right[(m, P, *c)] - q.right[(m, W, *c)]), np.nan))
            rows.append([m, NAMES[c[0]], "on" if c[1] else "off", str(int(ok.sum())), pct(p), pct(w), ci(fall)])
            r = q.recs[(m, W, *c)]
            of = lambda f: np.array([np.nan if x not in r else f(r[x]) for x in q.qids], float)
            line = [m, NAMES[c[0]], "on" if c[1] else "off"]
            if q.hit is not None:
                bad = np.array([x in q.hit for x in q.qids])
                line += [f"{pct(q.right[(m, W, *c)][ok & bad])} ({int((ok & bad).sum())})", pct(q.right[(m, P, *c)][ok & bad]), pct(q.right[(m, W, *c)][ok & ~bad])]
            more.append(line + [pct(of(lambda x: bool(x["unknown"]))), f"{np.nanmean(of(lambda x: sum(s in ('search', 'find') for s in x['steps']))):.2f}",
                                f"{np.nanmean(of(lambda x: x['turns'])):.2f}"])
    if not rows:
        return L + ["nothing finished yet", ""]
    L += ["Right answers (%), the fall in points:", ""] + table(["model", "agent", "thinking", "questions", "KB as it is", "40 % wrong", "the fall"], rows)
    head = ["right where the KB states a wrong object for a fact it needs (questions)", "the same questions, KB as it is", "right on the others"]
    return L + ["With 40 % of the KB's facts wrong:", ""] + table(
        ["model", "agent", "thinking", *(head if q.hit is not None else []), "unknown (%)", "searches a question", "turns a question"], more)


def first_reading(qs, models):
    rows = []
    for q in qs:
        for m in models:
            if q.there(m, MINE) and q.there(m, SAME_WORDS):
                w, p = q.diff(m, W, MINE, SAME_WORDS), q.diff(m, P, MINE, SAME_WORDS)
                rows.append([TITLES.get(q.name, q.name), m, ci(w), "helps" if w[0] >= 5 and w[1] > 0 else "does not" if w[0] < 2 else "between",
                             ci(p), "free" if p[0] >= -2 else "has a price" if p[0] < -5 else "between"])
    return [] if not rows else ["C1: the council against the same agent without it, no thinking, the same words (points):", ""] + table(
        ["set", "model", "40 % wrong: 2c - 2b", "", "KB as it is: 2c - 2b", ""], rows)


def against(qs, models, mine, rival, title, words=None, both=True):
    """Cell by cell, one agent minus another. words: what to say when the rule holds and when not; both: does it look at both worlds?"""
    rows, w40, p00 = [], [], []
    for q in qs:
        for m in models:
            if q.there(m, mine) and q.there(m, rival):
                w, p = q.diff(m, W, mine, rival), q.diff(m, P, mine, rival)
                w40, p00 = w40 + [w[0]], p00 + [p[0]]
                rows.append([TITLES.get(q.name, q.name), m, *q.side_by_side(m, W, mine, rival), ci(w), "+" if w[0] >= 3 else "LOSES" if w[0] <= -3 else "level",
                             *q.side_by_side(m, P, mine, rival), ci(p), "fine" if p[0] >= -2 else "under -2"])
    if not rows:
        return []
    good, bad, fine = sum(x >= 3 for x in w40), sum(x <= -3 for x in w40), sum(x >= -2 for x in p00)
    holds = good >= 4 and not bad and (fine >= 4 or not both)
    says = "" if not words else f" -> {len(rows)} of 6 cells so far: open" if len(rows) < 6 else f" -> {words[0] if holds else words[1]}"
    return [title, ""] + table(["set", "model", f"40 % wrong: {mine[0]}", rival[0], "difference", "", f"KB as it is: {mine[0]}", rival[0], "difference", ""], rows) + [
        f"40 % wrong: {good} at +3 or above, {bad} at -3 or below. KB as it is: {fine} at -2 or above.{says}", ""]


def controls(qs, models):
    """What each part of the council is for: the same agent with a council that lacks it."""
    rows = []
    for q in qs:
        for m in models:
            for c in CONTROLS:
                if q.there(m, MINE) and q.there(m, (c, False)):
                    rows.append([TITLES.get(q.name, q.name), m, "2c minus " + NAMES[c], ci(q.diff(m, W, MINE, (c, False))), ci(q.diff(m, P, MINE, (c, False)))])
    return [] if not rows else ["The council against councils that lack a part of it, no thinking (points; part of no reading):", ""] + table(
        ["set", "model", "", "40 % wrong", "KB as it is"], rows)


class Repairs:
    """What became of the KB's facts the agents asked for, held against the KB as it is. Only the report knows which facts are wrong."""

    def __init__(self, root, kg, seed):
        self.root, self.path, self.seed, self.kgs = root, kg, seed, {}

    def world(self, w):
        if P not in self.kgs:
            self.kgs[P] = KG(self.path)
        if w not in self.kgs:
            self.kgs[w] = Wrong(self.kgs[P], 0.4, self.seed)
        return self.kgs[w]

    def one(self, corpus, w, m):
        """The counts of one folder, kept in repair.json as long as no fact was added."""
        d = os.path.join(self.root, corpus, w, m)
        if not os.path.exists(os.path.join(d, "trust.json")):
            return None
        test, recs = json.load(open(os.path.join(d, "trust.json"), encoding="utf-8")), read(os.path.join(d, "checks.jsonl"))
        kept = os.path.join(d, "repair.json")
        if os.path.exists(kept):
            old = json.load(open(kept, encoding="utf-8"))
            if old["heard"] == len(recs) and old["trust"] == test["trust"]:
                return old
        now, true = self.world(w), self.world(P)
        n, sound, examples = Counter(), [], {}
        for r in recs:
            good = set(true.objects(r["row"], r["relation"]))
            broken = any(o not in good for o in now.objects(r["row"], r["relation"]))
            if r.get("audit"):
                sound.append(not broken)
                continue
            did = verdict(r, test["trust"])[0]
            fits = did in ("replaced", "both") and any(alike(true.title(o), v) or o in true.named("n", key(v)) for o in good for v in r["shows"])
            end = {"kept": "shown", "left": "shown", "hidden": "hidden"}.get(did, ("put right" if fits else "other") + (" beside it" if did == "both" else ""))
            n["wrong" if broken else "right", end] += 1
            if did != "kept" and broken == (w != P) and len(examples.setdefault(did, [])) < 3:
                examples[did].append([r["title"], r["relation"], r["kb_titles"][:3], r["said"], r["known"], r["shows"]])
        out = {"heard": len(recs), "trust": test["trust"], "keys": test["keys"], "audited": len(sound), "sound": float(np.mean(sound)) if sound else None,
               "counts": [[a, b, k] for (a, b), k in sorted(n.items())], "examples": examples}
        with open(kept + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(kept + ".part", kept)
        return out

    def report(self, models):
        worth, fixed, shown = [], [], []
        for corpus in ("own", "wiki18"):
            for w in (W, P):
                for m in models:
                    r = self.one(corpus, w, m)
                    if r is None:
                        continue
                    where = [{"own": "2WikiMultiHopQA", "wiki18": "PopQA, SimpleQuestions"}[corpus], "40 % wrong" if w == W else "as it is", m]
                    t, k = r["trust"], r["keys"]
                    worth.append(where + [f"{t['K']:.2f} ({k['K']})", "-" if r["sound"] is None else f"{r['sound']:.2f}", f"{t['T']:.2f} ({k['T']})", f"{t['M']:.2f} ({k['M']})"])
                    n = Counter({(a, b): c for a, b, c in r["counts"]})
                    bad, good = (sum(c for (a, _), c in n.items() if a == x) for x in ("wrong", "right"))
                    if not bad + good:
                        continue
                    share = lambda x, of: "-" if not of else f"{100 * x / of:.1f}"
                    left = n["wrong", "shown"] + n["wrong", "other"] + n["wrong", "other beside it"] + n["wrong", "put right beside it"] + n["right", "other"]
                    lost = n["right", "hidden"] + n["right", "other"]
                    word = ("repaired" if left <= bad / 2 else "not repaired") if w == W else "fine" if lost <= 0.03 * good else "too many lost"
                    fixed.append(where + [f"{bad + good:,}", share(bad, bad + good), share(left, bad + good), word,
                                          share(n["wrong", "put right"] + n["wrong", "put right beside it"], bad), share(n["wrong", "other"] + n["wrong", "other beside it"], bad),
                                          share(n["wrong", "hidden"], bad), share(n["wrong", "shown"], bad), share(n["right", "hidden"], good), share(n["right", "other"], good)])
                    for did, xs in r["examples"].items():
                        shown += [f"- {where[2]}, {where[1]}: {a} | {b}: KB {'; '.join(c)}. Passages {'; '.join(d) or '-'}. Model {'; '.join(e) or '-'}. -> {did}"
                                  + (f": {'; '.join(f)}" if did in ("replaced", "both") else "") for a, b, c, d, e, f in xs[:2]]
        L = []
        if worth:
            L += ["What each witness is worth, found out without an answer key (in brackets: the keys, facts on which the two others agree):", ""] + table(
                ["", "KB", "model", "the KB, by the audit", "the KB, in truth (never shown to the council)", "the passages, by the audit", "the model itself, by the audit"], worth)
        if fixed:
            L += ["C3: the KB's facts the agents asked for, before and after the council (%):", ""] + table(
                ["", "KB", "model", "facts", "wrong before", "wrong after", "", "of the wrong ones: put right", "another object put in", "hidden", "still shown",
                 "of the right ones: hidden", "another object put in"], fixed)
        return L + (["Some of them (statements made wrong for the test, not facts):", "", *shown[:16], ""] if shown else [])


def cost(mine, sets, models):
    """What the witnesses cost, next to what a thought costs."""
    rows, tests = [], []
    for q in sets:
        for m in models:
            for x, cond in (("off", MINE[0]), ("on", "2cg")):
                n, calls, saw, wrote, asked = 0, 0, 0, 0, Counter()
                for w in (P, W):
                    d = os.path.join(mine, x, q.name, w, m)
                    for r in read(os.path.join(d, "council_cost.jsonl")):
                        if cond in r["conds"].split(","):
                            c, s, t = (r[k] - z for k, z in zip(("calls", "read", "wrote"), r["audit"]))
                            calls, saw, wrote = calls + c, saw + s, wrote + t
                            if r["audit"][0]:
                                tests.append(r["audit"])
                    for r in read(os.path.join(d, "episodes.jsonl")):
                        if r["cond"] == cond:
                            n += 1
                            for e in r["council"]:
                                asked["found" if e["did"] else "none"] += 1
                turns = [t["tokens"] or 0 for w in (P, W) for t in read(os.path.join(mine, x, q.name, w, m, "think.jsonl"))]
                if n:
                    a = q.recs.get((m, W, cond, x == "on"), {}).values()
                    each = f"{np.mean(turns) * np.mean([r['turns'] for r in a]):,.0f}" if turns and a else "-"
                    rows.append([TITLES.get(q.name, q.name), m, NAMES[cond], str(n), f"{calls / n:.1f}", f"{saw / n:,.0f}", f"{wrote / n:,.0f}", each,
                                 "-" if not asked else f"{100 * asked['found'] / sum(asked.values()):.1f}"])
    if not rows:
        return []
    L = ["What the witnesses cost, both worlds together (a fact is asked about once, so the first agent that needs it pays):", ""] + table(
        ["set", "model", "agent", "episodes", "short questions an episode", "tokens they read", "tokens they write", "tokens the agent writes, its thoughts included",
         "entries with a relation to check (%)"], rows)
    if tests:
        c, s, t = np.mean(tests, axis=0)
        L += [f"The audit, once for a model, a world and a corpus: {c:,.0f} short questions, {s:,.0f} tokens read, {t:,.0f} written (mean of {len(tests)}).", ""]
    return L


def requests(sets, models):
    """How the agents' requests found their relation. The model matches those that do not begin with the name of one."""
    rows, lines = [], []
    for q in sets:
        for m in models:
            n, matched, missed = Counter(), Counter(), Counter()
            for w in (P, W):
                for r in q.recs.get((m, w, *MINE), {}).values():
                    for e in r["council"]:
                        n[e["by"] if e["did"] or e["by"] == "nobody" else "none"] += 1
                        if e["by"] == "model":
                            (matched if e["did"] else missed)[e["fact"].lower()[:60], "; ".join(sorted(e["did"]))] += 1
            if n:
                rows.append([TITLES.get(q.name, q.name), m, f"{sum(n.values()):,}"] + [f"{100 * n[x] / sum(n.values()):.1f}" for x in ("name", "model", "none", "nobody")])
                lines += [f"- {q.name}, {m}, matched: " + ". ".join(f"{a} -> {b} ({c})" for (a, b), c in matched.most_common(12)),
                          f"- {q.name}, {m}, matched with nothing: " + ". ".join(f"{a} ({c})" for (a, _), c in missed.most_common(12))]
    return [] if not rows else ["The entries the agents opened (2c) and the relation that was checked (%):", ""] + table(
        ["set", "model", "entries", "the request begins with its name", "the model matched it", "the model says none fits (the KB has no such fact)", "nothing was asked for, or an empty entry"],
        rows) + ["What the model did with the most frequent requests:", "", *lines, ""]


def small_try(sets, a):
    bad = cells = 0
    for q in sets:
        for x in a.want:
            c, think = x.split(":")
            for m in a.models:
                for w in getattr(a, "worlds", None) or (P, W):
                    v = q.right.get((m, w, c, think == "on"))
                    n = 0 if v is None else int((~np.isnan(v)).sum())
                    cells += 1
                    if n != len(q.qids):
                        print(f"[council] try, {q.name}, {w}, {c}, thinking {think}: {n} of {len(q.qids)} judged answers")
                        bad += 1
                    if c.startswith("2c"):
                        seats = sum(bool(r["council"]) for r in q.recs.get((m, w, c, think == "on"), {}).values())
                        if not seats:
                            print(f"[council] try, {q.name}, {w}, {c}: the council was never asked")
                            bad += 1
    print(f"[council] try: {cells} cells (set, world, condition), {bad} of them not as they should be")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", required=True, help="name=data folder:split:folders of runs")
    ap.add_argument("--facts", nargs="*", default=[], help="name=facts_wrong.json or facts_onehop.json")
    ap.add_argument("--mine", help="the folder of this job (off/, on/)")
    ap.add_argument("--checks")
    ap.add_argument("--kg", default="data/kg")
    ap.add_argument("--wrong-seed", type=int, default=1)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--has", nargs=3)
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--want", nargs="*", default=[], help="after a small try: condition:on or condition:off")
    a = ap.parse_args()
    facts, sets = dict(x.split("=", 1) for x in a.facts), []
    for x in a.set:
        name, where = x.split("=", 1)
        if a.has and name != a.has[0]:
            continue
        data, split, roots = where.split(":", 2)
        sets.append(Questions(name, data, split, roots.split(","), a.first, a.seed, [a.has[1]] if a.has else a.models))
        sets[-1].hit = wrong_facts(name, facts.get(name))
    if a.has:
        raise SystemExit(0 if sets and sets[0].there(a.has[1], (a.has[2], True)) else 3)
    if a.small:
        raise SystemExit(6 if small_try(sets, a) else 0)
    L = [x for q in sets for x in results(q, a.models)] + ["# The readings", ""] + first_reading(sets, a.models)
    L += against(sets, a.models, MINE, STRONGEST, "C2, go or stop: the council without thinking (2c) minus the best agent without one, which thinks and has to answer (2bg):", ("GO", "STOP"))
    L += against(sets, a.models, ("2cg", True), STRONGEST, "C4: both think and have to answer, with the council (2cg) minus without it (2bg):",
                 ("it helps an agent that thinks, too", "it does not help an agent that thinks"), both=False)
    L += against(sets, a.models, MINE, FIX, "The council without thinking (2c) minus the fix of 31 December, 2b with thinking (part of no reading):")
    L += controls(sets, a.models)
    if a.checks:
        L += Repairs(a.checks, a.kg, a.wrong_seed).report(a.models)
    L += requests(sets, a.models)
    if a.mine:
        L += cost(a.mine, sets, a.models)
    text = "\n".join(L)
    print(text)
    if a.out:
        part = f"{a.out}.{os.getpid()}.part"
        with open(part, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(part, a.out)
        print(f"[report] {a.out}")


if __name__ == "__main__":
    main()
