"""Where the gap questions are lost: python scripts/losses.py runs/<model> ... runs/wiki18/<model> ... --data data --out runs/losses.md

Reads the records only (no GPU). The loss of an answer is right(2f) - right(condition) for the same question and
model, so the losses add up to the difference 2f - condition of scripts/report.py. Every gap question needs a passage. How
far an episode came:
  never searched         no search at all
  missing fact unseen    searched, but no passage that states a missing fact was shown
  other fact unseen      every missing fact was shown, the fact the KB does have was not (neither its KB entry nor a passage)
  all facts seen         and still, some answers are wrong
Also writes compact.jsonl.gz next to --out: the records without the texts of the tools.
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from gaps.agent import facts_of, parse_action, parse_turn  # noqa: E402
from gaps.io import GAPS, read_jsonl  # noqa: E402
from gaps.text import loose  # noqa: E402
from report import B, TEXT, Run, ci, fmt, table, title  # noqa: E402

CONDS = ["2", "2r", "2b"]
STAGES = ["never searched", "missing fact unseen", "other fact unseen", "all facts seen"]
# no gap, and the gaps that come from how Wikidata5M was made
BY_DESIGN = ("in", "date", "other relation", "number or date")


def real(q):
    """Is a fact missing for another reason than that the KB has no dates or numbers and one relation per pair?"""
    return any(s not in BY_DESIGN for s in q["state"])


def searched(e):
    return bool(e["calls"].get("search") or e["calls"].get("find"))


def opened(entity, e, after=-1):
    """Was the KB entry of the entity shown (after a step)?"""
    return any(entity["id"] in l["ids"] and l["how"] == "exact" and l["step"] > after for l in e["lookups"])


def stage(q, e):
    if not searched(e):
        return 0
    seen = [s is not None for s in e["saw"]]
    missing = [i for i in (0, 1) if q["state"][i] != "in"]
    if not all(seen[i] for i in missing):
        return 1
    if not all(seen[i] or opened(q["xd"[i]], e) for i in (0, 1) if i not in missing):
        return 2
    return 3


def observations(e):
    """(tool, what it showed) for every step."""
    obs = [m["content"][len("Observation:\n"):] for m in e["messages"] if m["role"] == "user" and
           m["content"].startswith("Observation:\n")]
    return list(zip(e["steps"], obs))


class Gaps:
    """right[c]: questions x models of one category for each condition; nan where a record is missing."""

    def __init__(self, runs, w):
        self.runs, self.w, self.rng = runs, w, np.random.default_rng(0)
        self.qs = {c: [q for q in runs[0].qs if q["cat"] == c] for c in GAPS}

    def array(self, c, f, qs=None):
        return np.array([[f(q, r) for r in self.runs] for q in (self.qs[c] if qs is None else qs)], dtype=float)

    def right(self, cond):
        return lambda q, r: r.score(q["qid"], cond)

    def weighted(self, value, cats, keep=lambda q: True, w=None):
        """Mean over models and questions of value(q, r), categories weighted, with its interval."""
        tot = est = boot = 0
        for c in cats:
            v = self.array(c, value, [q for q in self.qs[c] if keep(q)])
            if not len(v):
                continue
            if np.isnan(v).any():
                return None
            v, p = v.mean(1), (w or self.w)[c]
            tot, est = tot + p, est + p * v.mean()
            boot = boot + p * (self.rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=B) / len(v) @ v)
        return tuple(100 * x / tot for x in (est, *np.percentile(boot, [2.5, 97.5]))) if tot else None

    def diff(self, a, b, cats=GAPS, keep=lambda q: True, w=None):
        x, y = self.right(a), self.right(b)
        return self.weighted(lambda q, r: x(q, r) - y(q, r), cats, keep, w)


def pct(v):
    return "-" if v is None or np.isnan(v) else f"{100 * v:.0f}%"


def one_corpus(corpus, runs, w, hard):
    L, G = [f"# Where the points are lost: {TEXT[corpus]} ({corpus})", ""], Gaps(runs, w)
    conds = [c for c in CONDS if all((q["qid"], c) in r.ep for r in runs for q in r.qs)]
    ep = lambda q, r, c: r.ep[(q["qid"], c)]
    where = {"gaps": GAPS, **{c: (c,) for c in GAPS}}

    def ratio(cats, top, base):
        """Weighted share of the episodes with `base` that also have `top`."""
        a = sum(w[c] * G.array(c, lambda q, r: top(q, r) * base(q, r)).mean() for c in cats if G.qs[c])
        b = sum(w[c] * G.array(c, base).mean() for c in cats if G.qs[c])
        return a / b if b else np.nan

    L += ["## 1. Points lost against the filled KB, by how far the agent came (mean of the models)", "",
          "Each cell: points of `2f - condition` lost there [interval] (share of the episodes, right among them). The four "
          "cells add up to the difference.", ""]
    rows = []
    for c in conds:
        for name, cats in where.items():
            row = [c, name, ci(G.diff("2f", c, cats))]
            for s in range(4):
                here = lambda q, r, s=s: float(stage(q, ep(q, r, c)) == s)
                loss = G.weighted(lambda q, r: (r.score(q["qid"], "2f") - r.score(q["qid"], c)) * here(q, r), cats)
                row.append(f"{ci(loss)} ({pct(ratio(cats, here, lambda q, r: 1.0))}, "
                           f"{pct(ratio(cats, lambda q, r: r.score(q['qid'], c), here))})")
            rows.append(row)
    L += table(["condition", "questions", "2f - condition", *STAGES], rows)

    L += ["## 2. The answers of the first two kinds (% of these episodes, not weighted)", "",
          "from the KB: the wrong answer stands in a KB entry the agent was shown. named: a search named the entity of the "
          "missing fact (the first unseen one).", ""]
    rows = []
    for s in (0, 1):
        for c in conds:
            for name, cats in where.items():
                n, k = 0, Counter()
                for q in (q for x in cats for q in G.qs[x]):
                    for e, r in ((ep(q, r, c), r) for r in runs):
                        if stage(q, e) != s:
                            continue
                        kb = " ".join(f" {loose(o)} " for t, o in observations(e) if t == "kb_lookup")
                        n += 1
                        k["right" if r.score(q["qid"], c) else "unknown" if e["unknown"] else
                          "kb" if f" {loose(e['prediction'])} " in kb else "else"] += 1
                        k["calls"] += len(e["steps"])
                        if s:
                            i = next(i for i in (0, 1) if q["state"][i] != "in" and e["saw"][i] is None)
                            k["named"] += any(f" {x} " in f" {loose(y)} " for x in facts_of(q)[i][1] for y in e["queries"])
                if n:
                    rows.append([STAGES[s], c, name, f"{n} of {sum(len(G.qs[x]) for x in cats) * len(runs)}",
                                 *(pct(k[x] / n) for x in ("right", "unknown", "kb", "else")), f"{k['calls'] / n:.1f}",
                                 pct(k["named"] / n) if s else "-"])
    L += table(["", "condition", "questions", "episodes", "right", "unknown", "wrong, from the KB", "wrong, other",
                "tool calls", "named"], rows)

    L += ["## 3. How the gap shows itself (mean of the models, not weighted)", "",
          "no such entity: the KB answers that it has no entity with that name. entry without the fact: the entry is shown, "
          "the fact is not in it, and nothing says so.", ""]
    rows = []
    for name, keep in (("no such entity", lambda q: "no subject" in q["state"]),
                       ("entry without the fact", lambda q: "no subject" not in q["state"])):
        qs = [q for c in GAPS for q in G.qs[c] if keep(q)]
        flat = {"all": qs}
        sub = Gaps(runs, {"all": 1})
        sub.qs = flat
        for c in conds:
            share = lambda f: pct(np.mean([[f(q, ep(q, r, c)) for r in runs] for q in qs])) if qs else "-"
            rows.append([name, str(len(qs)), c, share(lambda q, e: not searched(e)), share(lambda q, e: stage(q, e) >= 2),
                         *(fmt(100 * sub.array("all", sub.right(x)).mean() if qs else None) for x in ("s0", c, "2f")),
                         ci(sub.diff("2f", c, ("all",)))])
    L += table(["the KB shows", "questions", "condition", "never searched", "missing fact seen", "right, s0", "right", "right, 2f",
                "2f - condition"], rows)

    L += ["## 4. First fact missing (NA): after a passage gave the bridge entity D (mean of the models)", "",
          "to the KB: the entry of D was looked up later (with a find: together with passages). by passages: no, but a "
          "passage with the second fact was shown.", ""]
    rows = []
    for c in conds:
        k, ok = Counter(), Counter()
        for q in G.qs["NA"]:
            for r in runs:
                e = ep(q, r, c)
                if e["saw"][0] is None:
                    continue
                way = "to the KB" if opened(q["d"], e, e["saw"][0]) else "by passages" if e["saw"][1] is not None else "neither"
                k[way] += 1
                ok[way] += bool(r.score(q["qid"], c))
        n = sum(k.values())
        rows.append([c, f"{n} of {len(G.qs['NA']) * len(runs)}",
                     *(f"{pct(k[x] / n if n else np.nan)} ({pct(ok[x] / k[x] if k[x] else np.nan)} right)"
                       for x in ("to the KB", "by passages", "neither"))])
    L += table(["condition", "episodes", "to the KB", "by passages", "neither"], rows)

    literal = any("number or date" in q["state"] for c in GAPS for q in G.qs[c])
    L += ["## 5. Differences on parts of the gap questions (points, mean of the models)", "",
          "the last column leaves out the questions whose only gaps are "
          + ("numbers or dates." if literal else "dates or facts the KB has under another relation."), ""]
    have = {x for x in ("s0", "2", "2r", "2b", "2f", "2bf") if all((q["qid"], x) in r.ep for r in runs for c in GAPS for q in G.qs[c])}
    rows = []
    for a, b in (("2f", "2"), ("2f", "2r"), ("2f", "2b"), ("2bf", "2b"), ("2b", "2r"), ("2r", "2"), ("2", "s0"), ("2r", "s0"),
                 ("2b", "s0")):
        if {a, b} <= have:
            rows.append([f"{a} - {b}", *(ci(G.diff(a, b, (c,))) for c in GAPS), ci(G.diff(a, b, GAPS, real, hard))])
    L += table(["", *GAPS, "gaps, without " + ("numbers and dates" if literal else "dates and other relations")], rows)
    return L, conds


def examples(runs, cond, n):
    """Some wrong answers of each kind, from the last model: question, what was missing, what the agent did."""
    r, L, left = runs[-1], [f"# Wrong answers of {runs[-1].name}, condition {cond}, {runs[-1].cfg['corpus']}", ""], Counter()
    for q in r.qs:
        if q["cat"] not in GAPS or (q["qid"], cond) not in r.ep or r.score(q["qid"], cond) or not r.score(q["qid"], "2f"):
            continue
        e = r.ep[(q["qid"], cond)]
        s = stage(q, e)
        if left[s, q["cat"]] >= n:
            continue
        left[s, q["cat"]] += 1
        did = []
        for m in e["messages"]:
            if m["role"] == "assistant":
                kind, payload, _ = parse_turn(m["content"])
                if kind == "action":
                    tool, args = parse_action(payload)
                    did.append(f"{tool}({', '.join(str(v) for v in args.values())})")
        names = [q["x"]["title"], q["d"]["title"], q["y"]["label"]]
        gone = "; ".join(f"{names[i]} | {q['relations'][i]} | {names[i + 1]} ({q['state'][i]})" for i in (0, 1)
                         if q["state"][i] != "in")
        L += [f"- [{STAGES[s]}, {q['cat']}] {q['question']}", f"  not in the KB: {gone}. Answer: {q['answer']}",
              f"  {' -> '.join(did)} -> {e['prediction'][:80]}"]
    return L + [""]


def compact(runs, path):
    keep = ("qid", "cond", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw", "host")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for r in runs:
            for k, e in r.ep.items():
                shown = [[int(x.split("]")[0]) for x in ("\n" + o).split("\n[P")[1:] if x.split("]")[0].isdigit()]
                         for t, o in observations(e)]
                f.write(json.dumps({"model": r.name, "corpus": r.cfg["corpus"], **{x: e[x] for x in keep if x in e}, "yes": r.yes.get(k),
                                    "said": [m["content"] for m in e["messages"] if m["role"] == "assistant"],
                                    "shown": shown}, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[losses] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", type=int, default=1, help="wrong answers printed per kind and category (0: none)")
    a = ap.parse_args()
    allq = read_jsonl(os.path.join(a.data, "questions.jsonl"))
    runs = [r for r in (Run(d, allq) for d in a.runs if os.path.exists(os.path.join(d, "run.json"))) if r.ep]
    size = Counter(q["cat"] for q in allq)
    w, hard = ({c: n[c] / sum(n[x] for x in GAPS) for c in GAPS} for n in (size, Counter(q["cat"] for q in allq if real(q))))
    L = title(a.data)
    for corpus in TEXT:
        group = [r for r in runs if r.cfg["corpus"] == corpus]
        if not group:
            continue
        if any((q["qid"], "2f") not in r.ep for r in group for q in r.qs if q["added"]):
            print(f"[losses] {corpus}: not every model has finished, left out")
            continue
        lines, conds = one_corpus(corpus, group, w, hard)
        L += lines
        if corpus == "own" and a.examples:
            for c in conds:
                L += examples(group, c, a.examples) if c != "2r" else []
    text = "\n".join(L)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    compact(runs, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact.jsonl.gz"))


if __name__ == "__main__":
    main()
