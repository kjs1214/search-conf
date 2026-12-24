"""Tables from the records: python scripts/report.py runs/<model> ... runs/wiki18/<model> ... --data data --out runs/report.md

Runs that searched the same passages are reported together, and the two sets of passages side by side at the end.
An answer is right when it equals the reference or one of its other names (rule), or when the judge says it is the same.
Per category the sampled questions stand for all questions of that category: "gaps" and "all" are weighted by the
number of chain questions in each. Intervals: 95%, questions resampled within categories, the same ones for every model.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import prompts  # noqa: E402
from gaps.io import CATS, GAPS, read_jsonl, sample  # noqa: E402
from gaps.text import em_f1  # noqa: E402

TEXT = {"own": "the benchmark's own paragraphs", "wiki18": "all of Wikipedia (2018)"}
CONDS = ["s0", "s0b", "2", "2r", "2b", "2f", "2bf"]
LATER = ("s0b", "2bf")                   # joined after the first experiment: not every run has them
DIFFS = [("2", "s0", "all"), ("2", "s0", "NP"), ("2", "s0", "gaps"), ("2f", "2", "gaps"), ("2r", "2", "gaps"),
         ("2f", "2r", "gaps"), ("2r", "s0", "gaps"), ("2f", "s0", "gaps"), ("2r", "2", "NP"),
         ("2f", "2b", "gaps"), ("2b", "2r", "gaps"), ("2b", "s0", "gaps"), ("2b", "2", "NP"), ("2bf", "2b", "gaps"),
         ("2bf", "2f", "gaps"), ("2b", "s0b", "gaps"), ("2b", "s0b", "NP"), ("2b", "s0b", "all"), ("s0b", "s0", "gaps"),
         ("s0b", "s0", "all")]
BENCH = {"hotpot": "HotpotQA questions whose two facts people wrote down (R4C)"}
WHY = ["date", "empty", "other relation", "no subject", "no object", "other value"]
B = 4000


class Run:
    """The records of one model with one set of passages, for the questions of the sample."""

    def __init__(self, d, allq):
        self.name, self.dir = os.path.basename(d.rstrip("/")), d
        self.cfg = {"corpus": "own", **json.load(open(os.path.join(d, "run.json")))}
        self.qs = sample(allq, self.cfg["split"], self.cfg["n"], self.cfg["seed"])
        self.gold = {q["qid"]: q["answer"] for q in self.qs}
        recs = lambda name: [r for r in read_jsonl(os.path.join(d, name)) if r["qid"] in self.gold]
        self.ep = {(r["qid"], r["cond"]): r for r in recs("episodes.jsonl")}
        self.closed = {r["qid"]: r for r in recs("closed.jsonl")}
        self.yes = {(r["qid"], r["cond"]): r["yes"] for r in recs("judge.jsonl")}
        self.unjudged = sum(1 for k, r in self.ep.items() if not r["rule"] and not r["unknown"] and k not in self.yes)

    def score(self, qid, cond, how="ok"):
        """how: ok (rule or judge), rule, em, f1. nan: no record."""
        r = self.closed.get(qid) if cond == "cb" else self.ep.get((qid, cond))
        if r is None:
            return np.nan
        if how in ("em", "f1"):
            return em_f1(r["prediction"], self.gold[qid])[how == "f1"]
        return float(r["rule"] or (how == "ok" and self.yes.get((qid, cond), False)))


def only_run(runs):
    """Conditions that joined later are left out of the tables where they have not been run."""
    for new in LATER:
        if not any(c == new for r in runs for _, c in r.ep):
            CONDS[:] = [c for c in CONDS if c != new]
            DIFFS[:] = [d for d in DIFFS if new not in d]


def title(data):
    """The benchmark's name and how easy its search is, for all but the first one."""
    path, L = os.path.join(data, "data.json"), []
    name = json.load(open(path)).get("benchmark") if os.path.exists(path) else None
    if name:
        L += [f"# Benchmark: {BENCH[name]}", ""]
        for path in [p for p in (os.path.join(data, f"search_own_{e}.json") for e in ("e5", "hash")) if os.path.exists(p)][:1]:
            s = json.load(open(path))
            L += [f"Search for a fact by its name: its passage is among the first {s['top']} for {s['1st fact named -> 1st fact']}% "
                  f"of the first facts and {s['2nd fact named -> 2nd fact']}% of the second.", ""]
    return L


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def fmt(v):
    return "-" if v is None else f"{v:.1f}"


def ci(v):
    return "-" if v is None else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"


class Set:
    """Scores of a set of questions: category -> questions x models x conditions. Means and differences are weighted."""

    def __init__(self, runs, questions, w, how="ok"):
        self.rng, self.w, self.m, self.d = np.random.default_rng(0), w, {}, {}
        for c in CATS:
            q = [x["qid"] for x in questions if x["cat"] == c]
            if q:
                self.m[c] = 100 * np.array([[[r.score(x, k, how) for k in CONDS] for r in runs] for x in q])
                self.d[c] = self.draws(len(q))
        self.models = list(range(len(runs)))

    def draws(self, n):
        return self.rng.multinomial(n, np.full(n, 1 / n), size=B) / n

    def mean(self, where, cond, model=None):
        """One model, or the mean of all of them."""
        if model is None:
            v = [self.mean(where, cond, i) for i in self.models]
            return None if None in v else float(np.mean(v))
        v = [(p, self.m[c][:, model, CONDS.index(cond)]) for c, p in self.w[where].items() if c in self.m]
        if not v or any(np.isnan(x).all() for _, x in v):
            return None
        return sum(p * np.nanmean(x) for p, x in v) / sum(p for p, _ in v)

    def diff(self, x, y, where, models=None):
        """x - y, averaged over the models, with its interval; questions with a missing record are left out."""
        tot, est, boot = 0, 0, 0
        for c, p in self.w[where].items():
            if c not in self.m:
                continue
            m = self.m[c][:, self.models if models is None else models]
            d = (m[:, :, CONDS.index(x)] - m[:, :, CONDS.index(y)]).mean(1)
            keep = ~np.isnan(d)
            if not keep.any():
                return None
            dr = self.d[c] if keep.all() else self.draws(int(keep.sum()))
            tot, est, boot = tot + p, est + p * d[keep].mean(), boot + p * (dr @ d[keep])
        return (est / tot, *np.percentile(boot / tot, [2.5, 97.5])) if tot else None


def one_corpus(corpus, runs, w):
    """The tables for the runs that searched one set of passages; and its two Sets for the comparison."""
    qs, names, every = runs[0].qs, [r.name for r in runs], range(len(runs))
    if any([q["qid"] for q in r.qs] != [q["qid"] for q in qs] for r in runs):
        raise SystemExit("[report] the runs are on different questions")
    n_cat = Counter(q["cat"] for q in qs)
    sizes = ", ".join(f"{c} {n_cat[c]}" for c in CATS)
    shares = ", ".join("{} {:.1f}%".format(c, 100 * w["all"][c]) for c in CATS)
    L = [f"# Passages: {TEXT[corpus]} ({corpus})", "",
         f"Prompts {prompts.VERSION}; {len(qs)} questions of the {runs[0].cfg['split']} half ({sizes}); weights {shares}.",
         "s0 passages only; " + ("s0b = 2b without the KB; " if "s0b" in CONDS else "")
         + "2 KB and passages; 2r = 2 + go back to the KB; 2b = every step shows the KB and the passages; "
         "2f = 2 with the missing facts in the KB" + ("; 2bf = 2b with them" if "2bf" in CONDS else "")
         + " (gap questions only).", ""]

    L += ["## 1. Records", ""]
    rows = []
    for r in runs:
        want = sum(len(qs) if not prompts.CONDITIONS[c]["filled"] else sum(bool(q["added"]) for q in qs) for c in CONDS
                   if c not in LATER or any(k == c for _, k in r.ep))
        for c in CONDS:
            e = [v for (q, k), v in r.ep.items() if k == c]
            if e:
                f = Counter(v["finish"] for v in e)
                rows.append([r.name, c, str(len(e)), " / ".join(str(f[x]) for x in ("answer", "budget", "format", "context")),
                             f"{100 * np.mean([v['unknown'] for v in e]):.0f}%",
                             f"{np.mean([v['format_errors'] for v in e]):.2f}", f"{np.mean([v['turns'] for v in e]):.1f}"])
        without = f"{len(r.closed)} of {len(qs)} without tools, " if corpus == "own" else ""
        have = sum(k in CONDS for _, k in r.ep)
        L.append(f"- {r.name}: {have} of {want} episodes, {without}{len(r.yes)} read by the judge, "
                 f"{r.unjudged} still to judge" + ("" if have == want and not r.unjudged else "   <-- NOT COMPLETE"))
    L += [""] + table(["model", "condition", "episodes", "ended by answer / budget / format / context", "unknown",
                       "format errors", "model calls"], rows)

    S, R = Set(runs, qs, w), Set(runs, qs, w, "rule")
    L += ["## 2. Right answers (%)", ""]
    cols, both = [*CATS, "gaps", "all"], [*every, None]
    label = lambda i: "**mean**" if i is None else names[i]
    L += table(["model", "condition", *cols], [[label(i), c, *(fmt(S.mean(x, c, i)) for x in cols)] for i in both for c in CONDS])
    L += ["EM and F1 against the reference answer alone, as papers report them (no other names, no judge).", ""]
    E = {k: Set(runs, qs, w, k) for k in ("em", "f1")}
    L += table(["model", "condition", "EM gaps", "EM all", "F1 gaps", "F1 all"],
               [[label(i), c, *(fmt(E[k].mean(x, c, i)) for k in ("em", "f1") for x in ("gaps", "all"))]
                for i in both for c in CONDS])

    L += ["## 3. Differences (points)", ""]
    L += table(["", "questions", "mean of the models", *names],
               [[f"{x} - {y}", on, ci(S.diff(x, y, on)), *(ci(S.diff(x, y, on, [i])) for i in every)] for x, y, on in DIFFS])
    if any("other value" in q["state"] for q in qs):
        L += ["The same, mean of the models: by rule only (no judge); and without the questions whose slot holds another value "
              "in the KB.", ""]
        V = Set(runs, [q for q in qs if "other value" not in q["state"]], w)
        L += table(["", "questions", "rule only", "without other-value questions"],
                   [[f"{x} - {y}", on, ci(R.diff(x, y, on)), ci(V.diff(x, y, on))] for x, y, on in DIFFS])
    else:
        L += ["The same, mean of the models: by rule only (no judge).", ""]
        L += table(["", "questions", "rule only"], [[f"{x} - {y}", on, ci(R.diff(x, y, on))] for x, y, on in DIFFS])

    L += ["## 4. Gap questions by why the fact is missing (mean of the models, not weighted)", "",
          "A question with two missing facts counts in the row of each.", ""]
    gap = [q for q in qs if q["cat"] in GAPS]

    def plain(questions, cond):
        v = np.array([[r.score(q["qid"], cond) for r in runs] for q in questions])
        return None if not len(v) or np.isnan(v).all() else 100 * np.nanmean(v)
    rows = []
    there = {s for q in gap for s in q["state"]} - {"in"}
    for s in [s for s in WHY if s in there] + sorted(there - set(WHY)):
        z = [q for q in gap if s in q["state"]]
        rows.append([s, str(len(z)), *(fmt(plain(z, c)) for c in CONDS)])
    for t in sorted({q["type"] for q in gap}):
        z = [q for q in gap if q["type"] == t]
        rows.append([f"type: {t}", str(len(z)), *(fmt(plain(z, c)) for c in CONDS)])
    L += table(["missing because", "questions", *CONDS], rows)

    L += ["## 5. What the agents did (mean of the models, not weighted)", "",
          "opened X / D: the KB entry of the question's entity / of the bridge entity was shown. fact 1 / 2 read: "
          + ("the passage of the first / second fact was shown with its value." if corpus == "own" else
             "a passage that names the subject and the value of the first / second fact was shown.")
          + " A find of 2b counts as a kb_lookup and as a search.", ""]
    rows = []
    opened = lambda k: lambda q, v: any(q[k]["id"] in l["ids"] and l["how"] == "exact" for l in v["lookups"])
    count = lambda t: lambda q, v: v["calls"].get(t, 0) + (v["calls"].get("find", 0) if t != "read" else 0)
    for c in CONDS:
        for where in CATS:
            e = [(q, r.ep[(q["qid"], c)]) for q in qs if q["cat"] == where for r in runs if (q["qid"], c) in r.ep]
            if not e:
                continue
            m = lambda f: float(np.mean([f(q, v) for q, v in e]))
            rows.append([c, where, *(f"{m(count(t)):.2f}" for t in ("kb_lookup", "search", "read")),
                         *(f"{100 * m(f):.0f}%" for f in (lambda q, v: not count("search")(q, v), opened("x"), opened("d"),
                                                         lambda q, v: v["saw"][0] is not None,
                                                         lambda q, v: v["saw"][1] is not None, lambda q, v: v["unknown"]))])
    L += table(["condition", "questions", "kb_lookup", "search", "read", "never searched", "opened X", "opened D",
                "fact 1 read", "fact 2 read", "unknown"], rows)

    if any(r.closed for r in runs):
        L += ["## 6. Without any tool (%)", ""]
        rows = []
        for r in runs:
            v = {c: [r.score(q["qid"], "cb") for q in qs if q["cat"] == c] for c in CATS}
            v = {c: 100 * float(np.nanmean(x)) if x and not np.isnan(x).all() else None for c, x in v.items()}
            rows.append([r.name, *(fmt(v[c]) for c in CATS),
                         *(fmt(None if None in v.values() else sum(p * v[c] for c, p in w[on].items())) for on in ("gaps", "all"))])
        L += table(["model", *cols], rows)
    return L, S, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allq = read_jsonl(os.path.join(a.data, "questions.jsonl"))
    runs = [r for r in (Run(d, allq) for d in a.runs if os.path.exists(os.path.join(d, "run.json"))) if r.ep]
    if not runs:
        raise SystemExit("[report] no records yet")
    only_run(runs)
    size = Counter(q["cat"] for q in allq)
    w = {"all": {c: size[c] for c in CATS}, "gaps": {c: size[c] for c in GAPS}, **{c: {c: 1} for c in CATS}}
    w = {k: {c: n / sum(v.values()) for c, n in v.items()} for k, v in w.items()}
    L, sets = title(a.data), {}
    for corpus in TEXT:
        group = [r for r in runs if r.cfg["corpus"] == corpus]
        if group:
            lines, *sets[corpus] = one_corpus(corpus, group, w)
            L += lines
    if len(sets) == 2:
        L += ["# Side by side (mean of the models)", "", "own: " + TEXT["own"] + "; wiki18: " + TEXT["wiki18"] + ".", ""]
        L += table(["right answers (%)", "questions", *TEXT],
                   [[c, on, *(fmt(sets[k][0].mean(on, c)) for k in TEXT)] for on in ("all", "gaps") for c in CONDS
                    if not (on == "all" and prompts.CONDITIONS[c]["filled"])])
        L += table(["difference (points)", "questions", *(f"{k}{x}" for k in TEXT for x in ("", ", rule only"))],
                   [[f"{x} - {y}", on, *(ci(s.diff(x, y, on)) for k in TEXT for s in sets[k])] for x, y, on in DIFFS])
    text = "\n".join(L)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
