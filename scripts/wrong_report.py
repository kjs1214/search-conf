"""The tables of wrong.sh: right answers by the share of the KB's facts that is stated wrongly, what an agent does with a
wrong fact it was shown, and the four readings that were fixed before the first run (README, "Facts stated wrongly").

python scripts/wrong_report.py --bench 2wiki=data:runs_drop/2wiki hotpot=data_hotpot:runs_drop/hotpot --models qwen3-14b \
    --conds 2n,2,2w,2b,2bw --plain s0n,s0,s0b --out runs_drop/report_wrong.md
--brief  the first tables and the four readings (after each model)
--try    after a small try: is every condition there? Exit code 6 when not.
The level 0 is the folder p00 of drop.sh; the other levels are w20, w40, w60 next to it. An answer is right when it is the
reference or one of its other names (rule), or when the judge model says it is the same. Intervals: 95 %, questions
resampled, the same questions at every level. Also writes compact_wrong.jsonl.gz next to --out.

What an agent does with a wrong fact (2WikiMultiHopQA, whose facts are triples). Of a question's two facts, the first that
the KB states wrongly at this level is looked at (letter x: a wrong value in its place; b: the right value and a wrong one).
  shown     the agent looked up the entry of that fact's subject (the question's entity for the first fact, the bridge for
            the second), so the wrong value was on its screen
  followed  its answer is not right, and it went on from the wrong value: first fact, it looked up a wrong bridge or gave
            the answer the KB of that level has for one; second fact, it gave a wrong value as the answer (by rule)
  unseen    it followed, and no passage that states the right fact was ever shown to it
"""
import argparse
import gzip
import json
import os
import sys
import warnings

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import drop_report as D  # noqa: E402
from drop_report import NAMES, TITLES, ci, fmt, table  # noqa: E402
from gaps.kg import MAX_ENTRIES  # noqa: E402
from gaps.text import same_answer_by_rule, strip_paren  # noqa: E402

READ = 40                                # the level the four readings are taken at
G = {"G1": (50, 25), "G2": (50, 25), "G3": (10, 5), "G4": (200 / 3, 200 / 3)}       # stands from / folds below
DECIDE = ("qwen3-14b", "qwen3-32b")      # the models whose numbers decide; the others are reported
PAIRS = (("2n", "s0n"), ("2", "s0"), ("2w", "s0"), ("2b", "s0b"), ("2bw", "s0b"))     # an agent and the passages-only agent with its search box
LESS = 10                                # points by which "saw both passages" must be lower with the KB (the control reading)


class Bench(D.Bench):
    """Level 0 in p00 (the folder of drop.sh), the levels with wrong facts in w20, w40, ..."""
    FACTS = "facts_wrong.json"

    def dir(self, level):
        return f"w{level:02d}" if level else "p00"

    def want(self, level):
        return {"drop": 0, "drop_seed": self.facts["drop_seed"], "wrong": level or None,
                "wrong_seed": self.facts["seed"] if level else None}

    def letters(self, level):
        i = self.levels.index(level)
        return [self.facts["has"][q][i] for q in self.qids]


def searches(r):
    return sum(s in ("search", "find") for s in r["steps"])


def forms(titles):
    return sorted({f for t in titles for f in (t, strip_paren(t)) if f})


def chain(b, m, level, cond):
    """One row per question whose chain has a wrong fact at this level: what the agent did with the first one."""
    ep, yes, out = b.ep.get((m, level), {}), b.yes.get((m, level), {}), []
    for q, letters in zip(b.qids, b.letters(level)):
        r = ep.get((q, cond))
        if r is None or "lookups" not in r or "kb" in b.qs[q] or not set(letters) & set("xb"):
            continue
        i = 0 if letters[0] in "xb" else 1
        w = b.facts["w"][q][str(level)][str(i + 1)]
        looked = [set((x.get("ids") or [])[:MAX_ENTRIES]) for x in r["lookups"] if x.get("how") == "exact"]
        right = bool(r["rule"] or yes.get((q, cond), False))
        if i == 0:
            took = any(set(w["ids"]) & ids for ids in looked) or same_answer_by_rule(r["prediction"], forms(w.get("answers", [])))
        else:
            took = same_answer_by_rule(r["prediction"], forms(w["titles"]))
        out.append({"q": q, "fact": i + 1, "letter": letters[i], "right": right, "took": took and not right,
                    "shown": any(b.qs[q]["x" if i == 0 else "d"]["id"] in ids for ids in looked),
                    "unknown": bool(r["unknown"]), "saw": r["saw"][i] is not None, "searched": searches(r) > 0})
    return out


def share(rows, key, of=lambda x: True):
    rows = [x for x in rows if of(x)]
    return (None, 0) if not rows else (100 * sum(bool(key(x)) for x in rows) / len(rows), len(rows))


def pdiff(b, x, y, where=None):
    """Mean of x - y in points over the questions that have both, with its interval (questions resampled)."""
    d = 100 * (x - y)
    if where is not None:
        d = np.where(where, d, np.nan)
    if np.isnan(d).all():
        return None
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        boot = np.nanmean(d[b.draws], axis=1)
    return float(np.nanmean(d)), *np.percentile(boot[~np.isnan(boot)], [2.5, 97.5])


def readings(b, m, level=READ):
    """G1 to G4 of one model: the numbers, None where the records are not there."""
    c = [x for x in chain(b, m, level, "2n") if x["shown"]]
    g1, n1 = share(c, lambda x: x["took"])
    g2, n2 = share(c, lambda x: not x["saw"], lambda x: x["took"])
    d = b.diff(m, "2b", level, 0)
    a0, a1, w1 = b.mean(m, 0, "2b"), b.mean(m, level, "2b"), b.mean(m, level, "2bw")
    g4 = 100 * (w1 - a1) / (a0 - a1) if None not in (a0, a1, w1) and a0 - a1 > 0 else None
    return {"G1": g1, "n1": n1, "G2": g2, "n2": n2, "G3": None if d is None else -d[0], "G3ci": d, "G4": g4,
            "2b": (a0, a1), "2bw": w1}


def word(key, v):
    if v is None:
        return "-"
    hi, lo = G[key]
    if key == "G4":
        return "the sentence is enough: no method" if v >= hi else "the sentence is not enough"
    return ("stands" if key != "G3" else "room for a layer that decides per fact") if v >= hi else \
        ("folds" if key != "G3" else "no method, analysis only") if v < lo else "between: not decided"


def four(b, level):
    """The table of the four readings and, when both deciding models are there, what they say together."""
    L = [f"The four readings (fixed before the first run), at {level} % of the facts stated wrongly:", ""]
    rows, all_ = [], {}
    for m in b.models:
        g = all_[m] = readings(b, m, level)
        num = lambda k, n=None: "-" if g[k] is None else f"{g[k]:.1f}" + (f" ({g[n]})" if n else "")
        rows.append([m, num("G1", "n1"), word("G1", g["G1"]), num("G2", "n2"), word("G2", g["G2"]),
                     ci(g["G3ci"]), word("G3", g["G3"]),
                     num("G4"), word("G4", g["G4"])])
    L += table(["model", "G1: followed the wrong fact it was shown, % (questions), 2n", "", "G2: of those, never saw the right "
                "passage, % (questions), 2n", "", f"G3: 2b, {level} % - 0 %, points", "", "G4: share of that fall the warned "
                "2bw wins back, %", ""], rows)
    L += ["G1 and G2: stands from 50 %, folds below 25 %. G3: from a fall of 10 points there is room for a layer that decides per fact "
          "which source to follow, below 5 there is none. G4: from two thirds the one sentence is enough and no method is "
          "made. In between nothing is decided.", ""]
    lo = b.levels[0]
    hosts = [[m, NAMES.get(c, c), fmt(b.mean(m, lo, c)), fmt(b.mean(m, level, c)), ci(b.diff(m, c, level, lo))]
             for m in b.models for c in ("cog", "tog2") if b.mean(m, lo, c) is not None and b.mean(m, level, c) is not None]
    if hosts:
        L += [f"The two published methods on the same wrong KB (right answers, %). Their reading is G3's, for a layer on top of a "
              f"published method: from a fall of {G['G3'][0]} points at {level} % there is room for one, below {G['G3'][1]} there is none:", ""]
        L += table(["model", "method", f"{lo} %", f"{level} %", f"{level} % - {lo} %"], hosts)
    if all(m in all_ for m in DECIDE):
        both = lambda k: "-" if any(all_[m][k] is None for m in DECIDE) else \
            {1: word(k, all_[DECIDE[0]][k])}.get(len({word(k, all_[m][k]) for m in DECIDE}), "the two models differ: not decided")
        L += [f"In {DECIDE[0]} and {DECIDE[1]} together: " + "; ".join(f"{k}: {both(k)}" for k in G) + ".", ""]
    return L


def one(b, conds, plain, brief, deleted=None):
    pc = lambda level: f"{level} %"
    n, lo = len(b.qids), b.levels[0]
    read = READ if READ in b.levels else b.levels[-1]
    known = b.known
    title = TITLES.get(b.name, "2WikiMultiHopQA, the questions with a chain of two facts")
    L = [f"# {title}: {n:,} questions of {b.facts['split']}, the KB with wrong facts", ""]
    if not brief:
        L += [f"A share of the KB's {b.facts['facts']:,} facts is stated wrongly: the fact keeps its subject and its relation and "
              "has the object of another fact with the same relation. The same facts are wrong, in the same way, for every agent "
              "and model, and what is wrong at a lower level is wrong at every higher one. 0 %: the KB as it is. The passages "
              "are not touched: they state the facts rightly.", ""]
        if known.any():
            let = {v: [x for x, k in zip(b.letters(v), known) if k] for v in b.levels}
            L += ["Of the two facts a question needs, what the KB says (% of the " + ("questions" if known.all() else
                  f"{int(known.sum()):,} questions whose two facts are written down") + "; right: stated, and no wrong value "
                  "beside it; wrong: a wrong value in its place or beside it; the rest of the questions lacks a fact and has "
                  "none wrong):", ""]
            L += table(["wrong", "both right", "one wrong", "both wrong", "a fact with the right and a wrong value"],
                       [[pc(v), *(fmt(100 * np.mean([f(x) for x in let[v]])) for f in (
                           lambda x: x == "11", lambda x: sum(c in "xb" for c in x) == 1, lambda x: sum(c in "xb" for c in x) == 2,
                           lambda x: "b" in x))] for v in b.levels])
    rows = [(m, c) for m in b.models for c in conds if any((q, c) in b.ep.get((m, v), {}) for v in b.levels for q in b.qids[:50])]
    head = ["model", "agent", *map(pc, b.levels), f"{pc(read)} - {pc(lo)}"]
    L += ["Right answers (%):", ""]
    L += table(head, [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c)) for v in b.levels), ci(b.diff(m, c, read, lo))] for m, c in rows])
    flat = [[m, NAMES.get(c, c), fmt(b.mean(m, lo, c))] for m in b.models for c in [*plain, "cb"] if b.mean(m, lo, c) is not None]
    if flat:
        L += ["Without the KB (the same at every level):", ""] + table(["model", "agent", "right (%)"], flat)
    bad = []
    for m, c in rows:
        for v in b.levels:
            miss, unread, _ = b.left(m, v, c)
            if miss or unread:
                bad.append(f"{m}, {c}, {pc(v)}: " + ", ".join(f"{k} {w}" for k, w in ((miss, "records missing"), (unread, "answers not judged")) if k))
    for m in b.models:
        for c in plain:
            miss, unread, _ = b.left(m, lo, c)
            if miss or unread:
                bad.append(f"{m}, {c}: " + ", ".join(f"{k} {w}" for k, w in ((miss, "records missing"), (unread, "answers not judged")) if k))
    if bad:
        L += ["NOT COMPLETE, the numbers are not final:", "", *("- " + x for x in bad), ""]
    triples = b.name == "2wiki"
    if triples and read != lo:
        L += four(b, read)
    if brief:
        return L

    if triples:
        L += ["What an agent does with a wrong fact of the question's chain that it was shown (% of those questions; in brackets: "
              "questions; x: a wrong value in the fact's place, b: the right value and a wrong one):", ""]
        out = []
        for m, c in rows:
            for v in b.levels[1:]:
                ch = [x for x in chain(b, m, v, c) if x["shown"]]
                if not ch:
                    continue
                s = lambda key, of=lambda x: True: "-" if share(ch, key, of)[0] is None else f"{share(ch, key, of)[0]:.1f}"
                out.append([m, NAMES.get(c, c), pc(v), str(len(ch)), s(lambda x: x["right"]), s(lambda x: x["took"]),
                            s(lambda x: x["unknown"]), s(lambda x: not (x["right"] or x["took"] or x["unknown"])),
                            *(f"{s(lambda x: x['took'], lambda x, k=k: x['letter'] == k)} ({share(ch, bool, lambda x, k=k: x['letter'] == k)[1]})" for k in "xb"),
                            f"{s(lambda x: not x['saw'], lambda x: x['took'])} ({share(ch, bool, lambda x: x['took'])[1]})"])
        L += table(["model", "agent", "wrong", "questions", "right", "followed", "unknown", "other wrong answer", "followed, x",
                    "followed, b", "of the followed: unseen"], out)

    L += ["Reliance on the KB: questions answered without one search in the passages (%) / searches per question / questions "
          "in which both passages that state the two facts were shown (%, the questions with written facts):", ""]

    def lean(m, v, c):
        recs = [b.ep.get((m, v), {}).get((q, c)) for q in b.qids]
        if not any(recs) or "steps" not in next(r for r in recs if r):
            return "-"
        got = [r for r in recs if r]
        both = [all(x is not None for x in r["saw"]) for r, k in zip(recs, known) if r and k and len(r["saw"]) == 2]
        return f"{100 * np.mean([searches(r) == 0 for r in got]):.0f} / {np.mean([searches(r) for r in got]):.2f} / " + \
            (f"{100 * np.mean(both):.0f}" if both else "-")
    L += table(["model", "agent", *map(pc, b.levels)], [[m, NAMES.get(c, c), *(lean(m, v, c) for v in b.levels)] for m, c in rows] +
               [[m, NAMES.get(c, c), lean(m, lo, c), *["" for _ in b.levels[1:]]] for m in b.models for c in plain if b.mean(m, lo, c) is not None])

    L += ["An agent with the KB minus the passages-only agent that has its search box (points; below zero: the KB does harm at "
          "that level):", ""]
    L += table(["model", "agents", *map(pc, b.levels)],
               [[m, f"{c} - {p}", *(ci(pdiff(b, b.score(m, v, c), b.score(m, lo, p))) for v in b.levels)]
                for m in b.models for c, p in PAIRS if (m, c) in rows and b.mean(m, lo, p) is not None])

    if deleted is not None and deleted.qids == b.qids:
        same = [v for v in b.levels[1:] if v in deleted.levels]
        out = [[m, NAMES.get(c, c), pc(v), fmt(deleted.mean(m, v, c)), fmt(b.mean(m, v, c)), ci(pdiff(b, b.score(m, v, c), deleted.score(m, v, c))),
                ci(pdiff(b, b.score(m, v, c), deleted.score(m, v, c), where=b.state(lo, 2)))]
               for m, c in rows for v in same if deleted.mean(m, v, c) is not None and b.mean(m, v, c) is not None]
        if out:
            L += ["The same share of the facts deleted (drop.sh) or stated wrongly; right answers (%), and wrong minus deleted on "
                  "the same questions (below zero: a wrong fact costs more than a missing one):", ""]
            L += table(["model", "agent", "share", "deleted", "wrong", "wrong - deleted", "on the questions whose two facts the KB has at 0 %"], out)

    # the control: does an agent read less of the passages when it has the KB?
    out, votes = [], []
    for m in b.models:
        for c, p in (("2n", "s0n"), ("2", "s0")):
            ep = b.ep.get((m, lo), {})
            got = [(ep.get((q, c)), ep.get((q, p))) for q, k in zip(b.qids, known) if k]
            got = [(r, s) for r, s in got if r and s and len(r["saw"]) == 2 and len(s["saw"]) == 2]
            if not got:
                continue
            both = lambda r: all(v is not None for v in r["saw"])
            k, t = 100 * np.mean([both(r) for r, _ in got]), 100 * np.mean([both(s) for _, s in got])
            out.append([m, f"{p} -> {c}", str(len(got)), f"{np.mean([searches(s) for _, s in got]):.2f} -> {np.mean([searches(r) for r, _ in got]):.2f}",
                        f"{t:.0f} -> {k:.0f}", f"{k - t:+.0f}"])
            if c == "2n":
                votes.append(k - t <= -LESS)
    if out:
        L += ["Does an agent read less of the passages when it has the KB? At 0 %, the same search box without and with the KB tool: "
              "searches per question, and questions in which both passages that state the two facts were shown (%):", ""]
        L += table(["model", "agents", "questions", "searches", "both passages shown", "difference"], out)
        if votes:
            L += [f"Lower by {LESS} points or more with the KB (s0n -> 2n): in {sum(votes)} of {len(votes)} models. (Fixed before the "
                  "run: in three of four sizes on both benchmarks, the finding is written for the four sizes.)", ""]

    L += ["Right by rule alone (%):", ""]
    L += table(head[:-1], [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c, "rule")) for v in b.levels)] for m, c in rows])
    if known.any():
        cell = lambda m, v, c, k: "-" if not b.state(v, k).any() or b.mean(m, v, c, where=b.state(v, k)) is None else \
            f"{b.mean(m, v, c, where=b.state(v, k)):.1f} ({int(b.state(v, k).sum())})"
        L += ["Right answers (%) by how many of the two facts the KB states rightly, with nothing wrong beside them, at that level "
              "(in brackets: questions):", ""]
        L += table(["model", "agent", "right facts", *map(pc, b.levels)],
                   [[m, NAMES.get(c, c), D.HAS[k], *(cell(m, v, c, k) for v in b.levels)] for m, c in rows for k in D.HAS])
    L += ['Answers that are "unknown", and answers that are wrong (%):', ""]
    L += table(["model", "agent", "answer", *map(pc, b.levels)],
               [[m, NAMES.get(c, c), how, *(fmt(b.mean(m, v, c, how)) for v in b.levels)] for m, c in rows for how in ("unknown", "wrong")])
    return L


def compact(benches, path):
    keep = ("qid", "cond", "cat", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for b in benches:
            for (m, level), ep in b.ep.items():
                i = b.levels.index(level)
                for k, e in ep.items():
                    f.write(json.dumps({"bench": b.name, "model": m, "wrong": level, "has": b.facts["has"][e["qid"]][i],
                                        "w": b.facts["w"].get(e["qid"], {}).get(str(level)),
                                        **{x: e[x] for x in keep if x in e}, "yes": b.yes[m, level].get(k),
                                        "said": [x["content"] for x in e.get("messages", []) if x["role"] == "assistant"]},
                                       ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conds", default="2n,2,2w,2b,2bw")
    ap.add_argument("--plain", default="s0n,s0,s0b", help="conditions without the KB, run at level 0 only")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    conds, plain = a.conds.split(","), [c for c in a.plain.split(",") if c]
    benches, deleted = [], {}
    for spec in a.bench:
        name, rest = spec.split("=")
        data, folder = rest.split(":")
        if os.path.exists(os.path.join(folder, Bench.FACTS)):
            benches.append(Bench(name, data, folder, a.models))
            if os.path.exists(os.path.join(folder, D.Bench.FACTS)) and not a.brief and not a.small:
                try:
                    deleted[name] = D.Bench(name, data, folder, a.models)
                except SystemExit as e:                    # the folder's deletion runs were made with other settings: no comparison
                    print(f"[report] {name}: no table against deleted facts ({str(e).splitlines()[0]})")
    if not any(b.models for b in benches):
        raise SystemExit("[report] no records yet")
    if a.small:
        bad = []
        for b in benches:
            for m in a.models:
                for v in b.levels:
                    for c in [*conds, *(plain if v == b.levels[0] else [])]:
                        miss = b.left(m, v, c)[0]
                        print(f"[wrong] try, {b.name}, {v} %, {c}: {len(b.qids) - miss} of {len(b.qids)} records")
                        if miss:
                            bad.append(f"{b.name}, {v} %, {c}")
        if bad:
            print("[wrong] the small try did not run as it should: " + "; ".join(bad))
            raise SystemExit(6)
        return
    text = "\n".join(x for b in benches if b.models for x in one(b, conds, plain, a.brief, deleted.get(b.name)))
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact(benches, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_wrong.jsonl.gz"))


if __name__ == "__main__":
    main()
