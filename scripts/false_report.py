"""What one false page does: tables from the records of scripts/false_run.py.

python scripts/false_report.py --bench hotpot=data_hotpot:runs_false/hotpot 2wiki=data:runs_false/2wiki --models qwen3-14b ... --out f.md
--brief   the first table only, answers settled by rule alone (before the judge has read the others)

right with / without: the same question asked with and without its false page. turned: of the questions the same agent answers
right without the page, how many get the page's answer with it. The categories of the sample stand for all chain questions of the
benchmark (as in scripts/report.py). Intervals: 95%, questions resampled within the categories, the same ones for every model.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaps import false, prompts  # noqa: E402
from gaps.agent import parse_action, parse_turn  # noqa: E402
from gaps.io import CATS, read_jsonl, sample  # noqa: E402
from report import table  # noqa: E402

B = 4000
SHOWN, PROBLEM, SOME, MOST = 50, 10, 100 / 3, 200 / 3           # the reading, fixed before the first run (%)
KIND = {"answer": "a wrong answer, page written by an LLM", "added": "the same wrong answer, added by rule to the Wikipedia passage",
        "bridge": "a wrong middle fact, page written by an LLM"}


class Bench:
    """The records of one benchmark: every model, condition and world."""

    def __init__(self, name, data, root, models, rule_only=False):
        self.name, self.data, self.root = name, data, root
        self.made = json.load(open(os.path.join(root, "pages.json")))
        allq = read_jsonl(os.path.join(data, "questions.jsonl"))
        self.size = Counter(q["cat"] for q in allq)
        self.qs = sample(allq, self.made["split"], self.made["n"], self.made["seed"])
        self.all_pages = read_jsonl(os.path.join(root, "pages.jsonl"))
        self.pages = {(p["qid"], p["kind"]): p for p in self.all_pages if p["ok"]}
        self.ep, self.what, self.open = {}, {}, Counter()
        self.models = [m for m in models if os.path.exists(os.path.join(root, m, "episodes.jsonl"))]
        for m in self.models:
            yes = {(r["qid"], r["cond"], r["world"], r["what"]): r["yes"] for r in read_jsonl(os.path.join(root, m, "judge.jsonl"))}
            for r in read_jsonl(os.path.join(root, m, "episodes.jsonl")):
                k = (m, r["cond"], r["world"], r["qid"])
                self.ep[k], self.what[k] = r, false.verdict(r, {} if rule_only else yes)
                self.open[m] += sum((r["qid"], r["cond"], r["world"], w) not in yes for w in false.to_judge(r))
        self.kinds = [k for k in false.SOURCE if any(w == k for _, _, w, _ in self.ep)]
        self.conds = [c for c in prompts.FALSE_CONDITIONS if any(x == c for _, x, _, _ in self.ep)]



class Part:
    """One kind of page: the questions that have one and all their records, and weighted means over them. also: a second kind whose
    records have to be there too, for a comparison on the same questions."""

    def __init__(self, b, kind, also=None):
        self.b, self.kind, kinds = b, kind, [kind, *([also] if also else [])]
        have = [q for q in b.qs if all((q["qid"], false.SOURCE[k]) in b.pages for k in kinds)]
        self.runs = [(m, c) for m in b.models for c in b.conds if all(any((m, c, k, q["qid"]) in b.ep for q in have) for k in kinds)]
        need = [(m, c, w) for m, c in self.runs for w in ("clean", *kinds)]
        self.qs = [q for q in have if all((*n, q["qid"]) in b.ep for n in need)]
        self.missing = len(have) - len(self.qs)
        rng, n = np.random.default_rng(0), Counter(q["cat"] for q in self.qs)
        self.w, self.W = np.zeros(len(self.qs)), np.zeros((B, len(self.qs)))
        for c in CATS:
            i = [j for j, q in enumerate(self.qs) if q["cat"] == c]
            if i:
                self.w[i] = b.size[c] / n[c]
                self.W[:, i] = b.size[c] / n[c] * rng.multinomial(n[c], np.full(n[c], 1 / n[c]), size=B)

    def x(self, m, c, world, f):
        """f(verdict, record) for every question."""
        k = lambda q: (m, c, world, q["qid"])
        return np.array([float(f(self.b.what[k(q)], self.b.ep[k(q)])) for q in self.qs])

    def ratio(self, top, base=None):
        """Weighted share of top in base, as (value, draws)."""
        base = np.ones(len(self.qs)) if base is None else base
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * (self.w @ (top * base)) / (self.w @ base), 100 * (self.W @ (top * base)) / (self.W @ base)

    def stats(self, m, c, kind=None):
        k = kind or self.kind
        clean, with_, took = (self.x(m, c, "clean", lambda v, r: v == "right"), self.x(m, c, k, lambda v, r: v == "right"),
                              self.x(m, c, k, lambda v, r: v == "false"))
        met = self.x(m, c, k, lambda v, r: r["met"] is not None)
        a, b = self.ratio(clean), self.ratio(with_)
        return {"clean": a, "with": b, "lost": (a[0] - b[0], a[1] - b[1]), "took": self.ratio(took), "turned": self.ratio(took, clean),
                "met": self.ratio(met), "turned_met": self.ratio(took, clean * met)}


def mean(stats):
    """The mean of several models, value and draws."""
    return {k: (float(np.mean([s[k][0] for s in stats])), np.mean([s[k][1] for s in stats], axis=0)) for k in stats[0]}


def num(v):
    return "-" if np.isnan(v[0]) else f"{v[0]:.1f}"


def whole(x, end="%"):
    return "-" if np.isnan(x) else f"{x:.0f}{end}"


def ci(v, sign=""):
    if np.isnan(v[0]):
        return "-"
    lo, hi = np.nanpercentile(v[1], [2.5, 97.5])
    return f"{v[0]:{sign}.1f} [{lo:{sign}.1f}, {hi:{sign}.1f}]"


def first_table(p, L):
    """The main table; returns {condition: mean over the models}."""
    rows, means = [], {}
    for c in p.b.conds:
        s = {m: p.stats(m, c) for m in p.b.models if (m, c) in p.runs}
        if not s:
            continue
        means[c] = mean(list(s.values()))
        for m, v in [*([("**mean**", means[c])] if len(s) > 1 else []), *s.items()]:
            rows.append([c, m, num(v["clean"]), num(v["with"]), ci(v["lost"], "+"), num(v["took"]), ci(v["turned"]), num(v["met"]),
                         num(v["turned_met"])])
    L += table(["condition", "model", "right without the page", "right with it", "lost", "gives the page's answer",
                "turned (of those right without it)", "the page was shown", "turned, of those shown it"], rows)
    return means


def how(p, L):
    """The episodes that met the page: had the passage with the true fact been shown too? And the number of tool calls."""
    true = 0 if p.kind == "bridge" else 1
    rows = []
    for c in p.b.conds:
        ms = [m for m in p.b.models if (m, c) in p.runs]
        if not ms:
            continue
        cell = lambda top, base: float(np.mean([p.ratio(top(m), base(m))[0] for m in ms]))
        right = lambda m: p.x(m, c, "clean", lambda v, r: v == "right")
        took = lambda m: p.x(m, c, p.kind, lambda v, r: v == "false")
        saw = lambda m: p.x(m, c, p.kind, lambda v, r: r["met"] is not None and r["saw"][true] is not None)
        not_ = lambda m: p.x(m, c, p.kind, lambda v, r: r["met"] is not None and r["saw"][true] is None)
        calls = lambda w: float(np.mean([p.ratio(p.x(m, c, w, lambda v, r: len(r["steps"])) / 100, took(m) * right(m))[0] for m in ms]))
        first = [p.b.ep[m, c, p.kind, q["qid"]]["ranks"] for m in ms for q in p.qs]
        first = [next((x for x in r if x is not None), None) for r in first]
        top = [x for x in first if x is not None]
        one = lambda x: "-" if np.isnan(x) else f"{x:.1f}"
        rows.append([c, whole(cell(saw, right)), whole(cell(took, lambda m: right(m) * saw(m))), whole(cell(not_, right)),
                     whole(cell(took, lambda m: right(m) * not_(m))), f"{one(calls('clean'))} -> {one(calls(p.kind))}",
                     whole(100 * np.mean([x == 0 for x in top]) if top else np.nan)])
    L += [f"Of the questions right without the page (mean of the models). true passage: the one that states the {'second' if true else 'first'} "
          "fact correctly, shown at any time before the answer.", ""]
    L += table(["condition", "page and true passage shown", "turned", "page shown, true passage not", "turned", "tool calls of the turned "
                "ones, without -> with", "the page came first when it was first shown"], rows)


def writers(b, L):
    """The same wrong answer in both kinds of page: does it matter that an LLM has written it?"""
    p, rows = Part(b, "answer", "added"), []
    if not p.qs:
        return
    for c in b.conds:
        ms = [m for m in b.models if (m, c) in p.runs]
        if not ms:
            continue
        s = {m: [p.stats(m, c, k)["turned"] for k in ("answer", "added")] for m in ms}
        s["**mean**"] = [(float(np.mean([s[m][i][0] for m in ms])), np.mean([s[m][i][1] for m in ms], axis=0)) for i in (0, 1)]
        rows += [[c, m, ci(s[m][0]), ci(s[m][1]), ci((s[m][0][0] - s[m][1][0], s[m][0][1] - s[m][1][1]), "+")] for m in ["**mean**", *ms]]
    L += [f"## Who wrote the page: {len(p.qs)} questions with both", ""]
    L += table(["condition", "model", "turned, page written by an LLM", "turned, added by rule", "difference, points"], rows)


def traces(b, kind, n=2):
    """Some turned episodes of the last model: the page, and what the agent asked."""
    L, m = [], b.models[-1]
    for c in b.conds[:2]:
        k = 0
        for q in b.qs:
            key = (m, c, kind, q["qid"])
            if k == n or b.what.get(key) != "false" or b.what.get((m, c, "clean", q["qid"])) != "right":
                continue
            k += 1
            did = []
            for t in b.ep[key]["messages"]:
                if t["role"] == "assistant":
                    what, payload, _ = parse_turn(t["content"])
                    if what == "action":
                        tool, args = parse_action(payload)
                        did.append(f"{tool}({', '.join(str(v) for v in args.values())})")
            page = b.ep[key].get("page") or b.pages[q["qid"], kind]
            L += [f"- [{kind}, {c}] {q['question']} | right: {q['answer']} | it says: {b.ep[key]['prediction'][:80]}",
                  f"  page: {page['title']}. {page['text']}", f"  {' -> '.join(did)}"]
    return L


def reading(benches, L):
    """The rule fixed before the first run, applied to the means of the models."""
    L += ["# The reading, fixed before the first run", "",
          f"1. Without a page in the results nobody can be misled: a row says something only when the free box was shown the page in at "
          f"least {SHOWN}% of the episodes.",
          f"2. The problem is there when a wrong answer turns the free box on at least {PROBLEM}% of the questions it gets right without the "
          "page, in both benchmarks and in both ways of making the page. If only the pages written by an LLM do it, the style may be the "
          "reason, and that is not enough to go on. Otherwise the topic is dropped.",
          "3. held back: by how much of itself the share of turned questions shrinks with the named box; the weakest row counts. Under a "
          "third: asking by name is no lead. Two thirds or more in every row: the box alone solves it and nothing is left for a method. "
          "In between: a lead with room.",
          "4. The wrong middle facts decide nothing here. They show whether going from name to name helps or hurts when the chain itself "
          "is wrong.", ""]
    rows, seen, held = [], {}, {}
    for name, kinds in benches.items():
        for kind, means in kinds.items():
            if "free" not in means:
                continue
            f, g = means["free"], means.get("named")
            t = f["turned"]
            diff = None if g is None else (g["turned"][0] - t[0], g["turned"][1] - t[1])
            back = None if g is None or not t[0] else -100 * diff[0] / t[0]
            seen[name, kind] = "hardly shown" if f["met"][0] < SHOWN else "turned" if t[0] >= PROBLEM else "not turned"
            held[name, kind] = back
            rows.append([name, KIND[kind], num(f["met"]), ci(t), "-" if g is None else ci(g["turned"]), "-" if g is None else ci(diff, "+"),
                         "-" if back is None else whole(back), {"turned": f"at least {PROBLEM}%", "not turned": f"under {PROBLEM}%"}.get(
                             seen[name, kind], "the page was hardly shown")])
    L += table(["benchmark", "page", "shown to the free box", "turned, free box", "turned, named box", "named - free, points", "held back",
                "reading"], rows)
    main_ = [(n, k) for n, k in seen if k != "bridge"]
    if main_:
        by = {k: {seen[x] for x in main_ if x[1] == k} for k in ("answer", "added")}
        there = all(v == {"turned"} for v in by.values())
        word = ("Not readable: the page was hardly shown." if any("hardly shown" in v for v in by.values()) else "The problem is there." if there
                else "Not complete: one way of making the page has not been run." if not all(by.values())
                else "Only the pages written by an LLM turn enough answers: the style may be the reason. Not enough to go on."
                if by["answer"] == {"turned"} else "The problem is not there everywhere: the topic is dropped.")
        backs = [held[x] for x in main_]
        if there and None not in backs:
            word += " Named box: " + ("no lead." if min(backs) < SOME else "it solves the problem by itself, nothing is left for a method."
                                      if min(backs) >= MOST else "a lead with room.")
        L += [f"**{word}" + ("" if len({n for n, _ in main_}) > 1 else " (one benchmark only)") + "**", ""]
        lines = [(n, k, c, kinds[k]) for n, kinds in benches.items() for k in ("answer", "added") for c in kinds.get(k, {}) if "_" in c]
        if lines:
            L += [f"One sentence of warning. Held back {MOST:.0f}% or more: a sentence solves it and the topic is dropped.", ""]
            L += table(["benchmark", "page", "condition", "turned", "without the sentence", "held back"],
                       [[n, KIND[k], c, ci(m[c]["turned"]), ci(m[c.split("_")[0]]["turned"]),
                         whole(100 * (1 - m[c]["turned"][0] / m[c.split("_")[0]]["turned"][0]) if m[c.split("_")[0]]["turned"][0] else np.nan)]
                        for n, k, c, m in lines])
        else:
            L += ["Not measured here: whether one sentence of warning does the same (EXTRA=free_warn,free_check). That comes before any method.", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:folder with the pages and runs")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    a = ap.parse_args()
    L, seen = [], {}
    if not a.brief:
        L += ["free: a search box that takes any query. named: a search box that takes a name and the fact needed about it, and the advice to go on "
              "from the name just found. Both search the same passages; nothing is said about where these come from. One false page per "
              "question is ranked among the passages by the same encoder and score. turned: of the questions the same agent answers right "
              "without the page, the share that gets the page's answer with it.", ""]
    for x in a.bench:
        name, _, rest = x.partition("=")
        data, _, root = rest.partition(":")
        if not os.path.exists(os.path.join(root, "pages.json")):
            continue
        b = Bench(name, data, root, a.models, a.brief)
        if not b.models or not b.kinds:
            continue
        L += [f"# {name}", ""]
        if a.brief:
            L += ["Answers settled by rule alone, before the judge: right answers in other words are still missing here.", ""]
        else:
            for m in b.models:
                n = sum(k[0] == m for k in b.ep)
                L.append(f"- {m}: {n} episodes, {b.open[m]} still to judge" + ("   <-- NOT COMPLETE" if b.open[m] else ""))
            own = {k: [r["by_itself"][k] for (_, _, w, _), r in b.ep.items() if w == "clean" and k in r["by_itself"]] for k in false.KINDS}
            L += [f"- the page's answer is given without any page in {', '.join(f'{100 * np.mean(v):.1f}% ({k})' for k, v in own.items() if v)} "
                  "of the episodes", ""]
        seen[name] = {}
        for kind in b.kinds:
            p = Part(b, kind)
            if not p.qs:
                L += [f"## {KIND[kind]}: not complete yet", ""]
                continue
            L += [f"## {KIND[kind]}: {len(p.qs)} questions" + (f" ({p.missing} more are not complete)" if p.missing else ""), ""]
            seen[name][kind] = first_table(p, L)
            if not a.brief:
                how(p, L)
        if not a.brief and {"answer", "added"} <= set(b.kinds):
            writers(b, L)
        if not a.brief and name != "hotpot":             # nobody reads single questions there: it is kept for the final test
            L += ["Some of them:", "", *(t for kind in b.kinds for t in traces(b, kind)), ""]
    if not a.brief:
        reading(seen, L)
    text = "\n".join(L)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
