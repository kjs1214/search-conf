"""Tables from the records: python scripts/report.py runs/<model> ... --data data --out runs/report.md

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

CONDS = ["s0", "2", "2r", "2f"]
DIFFS = [("2", "s0", "all"), ("2", "s0", "NP"), ("2", "s0", "gaps"), ("2f", "2", "gaps"), ("2r", "2", "gaps"),
         ("2f", "2r", "gaps"), ("2r", "s0", "gaps"), ("2f", "s0", "gaps"), ("2r", "2", "NP")]
B = 4000


class Run:
    def __init__(self, d, qs):
        self.name, self.dir = os.path.basename(d.rstrip("/")), d
        self.cfg = json.load(open(os.path.join(d, "run.json")))
        self.ep = {(r["qid"], r["cond"]): r for r in read_jsonl(os.path.join(d, "episodes.jsonl"))}
        self.closed = {r["qid"]: r for r in read_jsonl(os.path.join(d, "closed.jsonl"))}
        self.yes = {(r["qid"], r["cond"]): r["yes"] for r in read_jsonl(os.path.join(d, "judge.jsonl"))}
        self.qs = sample(qs, self.cfg["split"], self.cfg["n"], self.cfg["seed"])
        self.unjudged = sum(1 for k, r in self.ep.items() if not r["rule"] and not r["unknown"] and k not in self.yes)

    def ok(self, qid, cond, rule_only=False):
        r = self.closed.get(qid) if cond == "cb" else self.ep.get((qid, cond))
        if r is None:
            return np.nan
        return float(r["rule"] or (not rule_only and self.yes.get((qid, cond), False)))


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allq = read_jsonl(os.path.join(a.data, "questions.jsonl"))
    runs = [Run(d, allq) for d in a.runs if os.path.exists(os.path.join(d, "run.json"))]
    runs = [r for r in runs if r.ep]
    if not runs:
        raise SystemExit("[report] no records yet")
    qs = runs[0].qs
    if any([q["qid"] for q in r.qs] != [q["qid"] for q in qs] for r in runs):
        raise SystemExit("[report] the runs are on different questions")
    size = Counter(q["cat"] for q in allq)
    w = {"all": {c: size[c] for c in CATS}, "gaps": {c: size[c] for c in GAPS}, **{c: {c: 1} for c in CATS}}
    w = {k: {c: n / sum(v.values()) for c, n in v.items()} for k, v in w.items()}
    rng = np.random.default_rng(0)

    def draws(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=B) / n

    class Set:
        """right/wrong of a set of questions: category -> questions x models x conditions."""

        def __init__(self, questions, rule_only=False):
            self.m, self.d = {}, {}
            for c in CATS:
                q = [x["qid"] for x in questions if x["cat"] == c]
                if q:
                    self.m[c] = 100 * np.array([[[r.ok(x, k, rule_only) for k in CONDS] for r in runs] for x in q])
                    self.d[c] = draws(len(q))

        def n(self, where):
            return sum(len(self.m[c]) for c in w[where] if c in self.m)

        def mean(self, where, model, cond):
            v = [(p, self.m[c][:, model, CONDS.index(cond)]) for c, p in w[where].items() if c in self.m]
            if not v or any(np.isnan(x).all() for _, x in v):
                return None
            return sum(p * np.nanmean(x) for p, x in v) / sum(p for p, _ in v)

        def diff(self, x, y, where, models):
            """x - y, averaged over the models; questions with a missing record are left out."""
            tot, est, boot, used = 0, 0, 0, 0
            for c, p in w[where].items():
                if c not in self.m:
                    continue
                d = (self.m[c][:, models, CONDS.index(x)] - self.m[c][:, models, CONDS.index(y)]).mean(1)
                keep = ~np.isnan(d)
                if not keep.any():
                    return None
                dr = self.d[c] if keep.all() else draws(int(keep.sum()))
                d = d[keep]
                tot, est, boot, used = tot + p, est + p * d.mean(), boot + p * (dr @ d), used + len(d)
            if not tot:
                return None
            return est / tot, *np.percentile(boot / tot, [2.5, 97.5]), used

    fmt = lambda v: "-" if v is None else f"{v:.1f}"
    ci = lambda v: "-" if v is None else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    every = list(range(len(runs)))
    names = [r.name for r in runs]
    n_cat = Counter(q["cat"] for q in qs)
    sizes = ", ".join(f"{c} {n_cat[c]}" for c in CATS)
    shares = ", ".join("{} {:.1f}%".format(c, 100 * w["all"][c]) for c in CATS)
    split = runs[0].cfg["split"]
    L = ["# Report", "", f"Prompts {prompts.VERSION}; {len(qs)} questions of the {split} half ({sizes}); weights {shares}.",
         "s0 passages only; 2 KB and passages; 2r = 2 + go back to the KB; 2f = 2 with the missing facts in the KB "
         "(gap questions only).", ""]

    L += ["## 1. Records", ""]
    rows = []
    for r in runs:
        want = sum(len(qs) if not prompts.CONDITIONS[c]["filled"] else sum(bool(q["added"]) for q in qs) for c in CONDS)
        for c in CONDS:
            e = [v for (q, k), v in r.ep.items() if k == c]
            if e:
                f = Counter(v["finish"] for v in e)
                rows.append([r.name, c, str(len(e)), " / ".join(str(f[x]) for x in ("answer", "budget", "format", "context")),
                             f"{100 * np.mean([v['unknown'] for v in e]):.0f}%",
                             f"{np.mean([v['format_errors'] for v in e]):.2f}", f"{np.mean([v['turns'] for v in e]):.1f}"])
        L.append(f"- {r.name}: {len(r.ep)} of {want} episodes, {len(r.closed)} of {len(qs)} without tools, "
                 f"{len(r.yes)} read by the judge, {r.unjudged} still to judge"
                 + ("" if len(r.ep) == want and not r.unjudged else "   <-- NOT COMPLETE"))
    L += [""] + table(["model", "condition", "episodes", "ended by answer / budget / format / context", "unknown",
                       "format errors", "model calls"], rows)

    S = Set(qs)
    L += ["## 2. Right answers (%)", ""]
    cols = [*CATS, "gaps", "all"]
    rows = []
    for i in [*every, None]:
        for c in CONDS:
            v = [S.mean(x, i, c) if i is not None else
                 (None if None in (z := [S.mean(x, j, c) for j in every]) else float(np.mean(z))) for x in cols]
            rows.append([names[i] if i is not None else "**mean**", c, *map(fmt, v)])
    L += table(["model", "condition", *cols], rows)

    L += ["## 3. Differences (points)", ""]
    rows = [[f"{x} - {y}", on, ci(S.diff(x, y, on, every)), *(ci(S.diff(x, y, on, [i])) for i in every)]
            for x, y, on in DIFFS]
    L += table(["", "questions", "mean of the models", *names], rows)

    L += ["The same, mean of the models: by rule only (no judge); and without the questions whose slot holds another value "
          "in the KB.", ""]
    R, V = Set(qs, True), Set([q for q in qs if "other value" not in q["state"]])
    L += table(["", "questions", "rule only", "without other-value questions"],
               [[f"{x} - {y}", on, ci(R.diff(x, y, on, every)), ci(V.diff(x, y, on, every))] for x, y, on in DIFFS])

    L += ["## 4. Gap questions by why the fact is missing (mean of the models, not weighted)", "",
          "A question with two missing facts counts in the row of each.", ""]
    gap = [q for q in qs if q["cat"] in GAPS]

    def plain(questions, cond):
        v = np.array([[r.ok(q["qid"], cond) for r in runs] for q in questions])
        return None if not len(v) or np.isnan(v).all() else 100 * np.nanmean(v)
    rows = []
    for s in ("date", "empty", "other relation", "no subject", "no object", "other value"):
        z = [q for q in gap if s in q["state"]]
        rows.append([s, str(len(z)), *(fmt(plain(z, c)) for c in CONDS)])
    for t in ("compositional", "inference"):
        z = [q for q in gap if q["type"] == t]
        rows.append([f"type: {t}", str(len(z)), *(fmt(plain(z, c)) for c in CONDS)])
    L += table(["missing because", "questions", *CONDS], rows)

    L += ["## 5. What the agents did (mean of the models, not weighted)", "",
          "opened X / D: the KB entry of the question's entity / of the bridge entity was shown. passage 1 / 2: the "
          "passage of the first / second fact was shown with its value.", ""]
    rows = []
    for c in CONDS:
        for where, z in [(k, [q for q in qs if q["cat"] == k]) for k in CATS]:
            e = [(q, r.ep[(q["qid"], c)]) for q in z for r in runs if (q["qid"], c) in r.ep]
            if not e:
                continue
            m = lambda f: float(np.mean([f(q, v) for q, v in e]))
            opened = lambda k: lambda q, v: any(q[k]["id"] in l["ids"] and l["how"] == "exact" for l in v["lookups"])
            count = lambda t: lambda q, v: v["calls"].get(t, 0)
            rows.append([c, where, *(f"{m(count(t)):.2f}" for t in ("kb_lookup", "search", "read")),
                         *(f"{100 * m(f):.0f}%" for f in (lambda q, v: "search" not in v["calls"], opened("x"), opened("d"),
                                                         lambda q, v: v["saw"][0] is not None,
                                                         lambda q, v: v["saw"][1] is not None, lambda q, v: v["unknown"]))])
    L += table(["condition", "questions", "kb_lookup", "search", "read", "never searched", "opened X", "opened D",
                "passage 1", "passage 2", "unknown"], rows)

    L += ["## 6. Without any tool (%)", ""]
    rows = []
    for r in runs:
        v = {c: [r.ok(q["qid"], "cb") for q in qs if q["cat"] == c] for c in CATS}
        v = {c: 100 * float(np.nanmean(x)) if x and not np.isnan(x).all() else None for c, x in v.items()}
        rows.append([r.name, *(fmt(v[c]) for c in CATS),
                     fmt(None if None in v.values() else sum(w["gaps"][c] * v[c] for c in GAPS)),
                     fmt(None if None in v.values() else sum(w["all"][c] * v[c] for c in CATS))])
    L += table(["model", *cols], rows)
    text = "\n".join(L)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
