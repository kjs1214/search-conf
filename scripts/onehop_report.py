"""The tables of onehop.sh: do the findings of wrong.sh hold on questions about one fact, with all of Wikipedia to search?

python scripts/onehop_report.py --bench popqa=data_popqa:runs_onehop/popqa simpleq=data_simpleq:runs_onehop/simpleq \
    --models qwen3-14b qwen3-32b --out runs_onehop/report_onehop.md
--brief  the first table and the readings (after each model)
--try    after a small try: is every condition there? Exit code 6 when not.
The worlds: p00 the KB as it is, p40 40 % of its facts deleted, w40 40 % stated wrongly. An answer is right when it is one of the
right answers (rule) or when the judge model says so. Intervals: 95 %, questions resampled, the same questions in every world.

AFFECTED questions: the KB states the fact as it is, and in the world at hand no right object is left (deleted: letter 0; wrong:
letter x of scripts/onehop_facts.py, a wrong object in its place).
  shown     the agent opened the entry of the question's entity, so the wrong value was on its screen
  followed  its answer is not right and names a wrong value that the entry has
  passage   it was shown a passage that names the question's entity and a right answer
The readings, fixed before the first run (README, "Questions about one fact"):
O1  2n, 40 % wrong: followed, of the affected questions whose wrong value it was shown. From 50 % the finding stands here too,
    under 25 % it does not
O2  2n: the share of the affected questions with at least one search, against the same questions with the KB as it is. How much
    more it rises when the fact is gone than when it is wrong: from 20 points the two part here too, under 10 they do not
O3  2b: right answers with 40 % deleted minus with 40 % wrong. From 5 points, with an interval above zero, there is room for a
    method here too, under 2 there is none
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
from gaps.text import loose, same_answer_by_rule, strip_paren  # noqa: E402
from report import ci, fmt, table  # noqa: E402

TITLES = {"popqa": "PopQA", "simpleq": "SimpleQuestions, the Wikidata version"}
NAMES = {"s0n": "passages only, no rule (s0n)", "s0b": "passages only (s0b)", "cb": "no tools", "2n": "the tools and no rule (2n)",
         "2b": "KB and passages in every step (2b)", "2bw": "2b, warned (2bw)", "2bt": "2b told to go with the passage (2bt)",
         "2be": "2b told even-handedly, passages above the KB (2be)", "2ne": "2n told even-handedly (2ne)"}
DECIDE = ("qwen3-14b", "qwen3-32b")
B, KEEP = 2000, 40


def read(path):
    """The records of a file that a job may be writing: a last line that is cut off is left alone."""
    out = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                out.append(json.loads(line))
    return out


def names_it(pred, forms):
    """Does the answer give one of these names (as it is, or as whole words in a longer answer)?"""
    p = f" {loose(pred)} "
    return same_answer_by_rule(pred, forms) or any(len(f) > 2 and f" {f} " in p for f in map(loose, forms))


class Bench:
    def __init__(self, name, data, folder, models):
        self.name, self.folder = name, folder
        self.f = json.load(open(os.path.join(folder, "facts_onehop.json"), encoding="utf-8"))
        self.gone, self.wrong = f"p{self.f['level']}", f"w{self.f['level']}"
        self.worlds = ("p00", self.gone, self.wrong)
        self.qids = list(self.f["has"])
        self.qs = {q["qid"]: q for q in read(os.path.join(data, "questions.jsonl")) if q["qid"] in self.f["has"]}
        self.ep, self.yes, self.models = {}, {}, []
        for m in models:
            for w in self.worlds:
                d = os.path.join(folder, w, m)
                if not os.path.exists(os.path.join(d, "run.json")):
                    continue
                cfg = json.load(open(os.path.join(d, "run.json")))
                want = {"drop": self.f["level"] if w == self.gone else 0, "wrong": self.f["level"] if w == self.wrong else None,
                        "seed": self.f["sample_seed"], "questions": self.f["questions"], "split": self.f["split"], "flat": True}
                if {k: cfg.get(k) for k in want} != want or cfg.get("n", 0) > self.f["n"]:
                    sys.exit(f"[report] {d} was not made with the settings of {folder}/facts_onehop.json\n  there {cfg}\n  here  {want}")
                recs = [r for n in ("episodes.jsonl", "closed.jsonl") for r in read(os.path.join(d, n)) if r["qid"] in self.qs]
                if recs and m not in self.models:
                    self.models.append(m)
                self.ep[m, w] = {(r["qid"], r["cond"]): r for r in recs}
                self.yes[m, w] = {(r["qid"], r["cond"]): r["yes"] for r in read(os.path.join(d, "judge.jsonl"))}
        self.draws = np.random.default_rng(0).integers(0, len(self.qids), (B, len(self.qids)))
        self.hit = {w: np.array([self.f["has"][q][w] == k for q in self.qids]) for w, k in ((self.gone, "0"), (self.wrong, "x"))}

    def conds(self, m, w):
        have = {c for _, c in self.ep.get((m, w), {})}
        return [c for c in NAMES if c in have]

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

    def followed(self, m, w, cond, of="wrong"):
        def one(r, ok):
            bad = self.f[of].get(r["qid"], [])
            return not ok and bool(bad) and names_it(r["prediction"], [f for t in bad for f in (t, strip_paren(t)) if f])
        return self.per(m, w, cond, one)

    def shown(self, m, w, cond):
        return self.per(m, w, cond, lambda r, ok: any(
            self.qs[r["qid"]]["s"]["id"] in (x.get("ids") or [])[:MAX_ENTRIES] for x in r.get("lookups", []) if x.get("how") == "exact"))

    def searched(self, m, w, cond, count=False):
        n = lambda r: sum(s in ("search", "find") for s in r.get("steps", []))
        return self.per(m, w, cond, lambda r, ok: n(r) if count else n(r) > 0)

    def passage(self, m, w, cond):
        return self.per(m, w, cond, lambda r, ok: bool(r.get("saw")) and r["saw"][0] is not None)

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

    def ratio(self, x, y, where):
        a, b = self.mean(x, where), self.mean(y, where)
        return None if a is None or not b else a / b


def even(a0, a, t, level):
    """The share of the KB at which the agent with it is as good as the one without it, on the line through two worlds."""
    if None in (a0, a, t):
        return "-"
    if a0 <= t:
        return "below 0"
    if a0 <= a:
        return "never"
    x = level * (a0 - t) / (a0 - a)
    return f"{x:.0f} %" if x <= 100 else "over 100 %"


def readings(b, m):
    w, g = b.wrong, b.gone
    x, y = b.hit[w], b.hit[g]
    shown = b.shown(m, w, "2n") == 1
    o1, n1 = b.mean(b.followed(m, w, "2n"), x & shown), int((x & shown).sum())
    base = b.searched(m, "p00", "2n")
    more = {k: b.diff(b.searched(m, k, "2n"), base, h) for k, h in ((g, y), (w, x))}
    o2 = None if None in more.values() else more[g][0] - more[w][0]
    o3 = b.diff(b.right(m, g, "2b"), b.right(m, w, "2b"))
    return {"O1": o1, "n1": n1, "O2": o2, "more": more, "O3": o3}


def word(k, r):
    v = r[k]
    if v is None:
        return "-"
    if k == "O3":
        return "room for a method" if v[0] >= 5 and v[1] > 0 else "no room" if v[0] < 2 else "between"
    hi, lo = {"O1": (50, 25), "O2": (20, 10)}[k]
    return "stands" if v >= hi else "does not" if v < lo else "between"


def report(b, brief):
    f, n, L = b.f, len(b.qids), []
    st = Counter(f["state"].values())
    L += [f"# {TITLES.get(b.name, b.name)}: {n:,} questions about one fact, passages: all of Wikipedia (2018)", "",
          f"The KB as it is states the fact of {100 * st['in'] / n:.1f} % of the questions, has only other objects under the relation for "
          f"{100 * st['other'] / n:.1f} %, nothing for {100 * st['gap'] / n:.1f} %, and not the entity for {100 * st['none'] / n:.1f} %. "
          f"With {f['level']} % of its facts deleted the fact is gone for {int(b.hit[b.gone].sum())} questions; with {f['level']} % stated "
          f"wrongly only a wrong value stands for {int(b.hit[b.wrong].sum())}.", "", "Right answers (%), all questions:", ""]
    out = []
    for m in b.models:
        for c in NAMES:
            v = {w: b.right(m, w, c) for w in b.worlds}
            a = {w: b.mean(v[w]) for w in b.worlds}
            if all(x is None for x in a.values()):
                continue
            out.append([m, NAMES[c], fmt(a["p00"]), fmt(a[b.gone]), fmt(a[b.wrong]), ci(b.diff(v[b.gone], v["p00"])),
                        ci(b.diff(v[b.wrong], v["p00"])), ci(b.diff(v[b.wrong], v[b.gone]))])
    lv = f["level"]
    L += table(["model", "agent", "KB as it is", f"{lv} % deleted", f"{lv} % wrong", "deleted - as it is", "wrong - as it is",
                "wrong - deleted"], out)
    L += ["The readings (README):", ""]
    out = []
    for m in b.models:
        r = readings(b, m)
        out.append([m, "-" if r["O1"] is None else f"{r['O1']:.1f} ({r['n1']})", word("O1", r), ci(r["more"][b.gone]), ci(r["more"][b.wrong]),
                    fmt(r["O2"]), word("O2", r), ci(r["O3"]), word("O3", r)])
    L += table(["model", "O1: followed, % (questions)", "", "searched, gone - as it is", "searched, wrong - as it is", "O2: the first minus the second",
                "", "O3: 2b, deleted - wrong", ""], out)
    L += ["The share of the KB at which an agent with it is no better than the same search box without it (on a straight line through "
          "0 % and the level that was run):", ""]
    out = []
    for m in b.models:
        for c, t in (("2n", "s0n"), ("2b", "s0b")):
            a0, plain = b.mean(b.right(m, "p00", c)), b.mean(b.right(m, "p00", t))
            out.append([m, f"{c} against {t}", *(even(a0, b.mean(b.right(m, w, c)), plain, lv) for w in (b.gone, b.wrong))])
    L += table(["model", "", "facts deleted", "facts wrong"], out)
    if brief:
        return L
    for w, what in ((b.wrong, f"The {int(b.hit[b.wrong].sum())} questions of which the KB states only a wrong value ({lv} % wrong)"),
                    (b.gone, f"The {int(b.hit[b.gone].sum())} questions whose fact is gone ({lv} % deleted)")):
        h, out = b.hit[w], []
        for m in b.models:
            for c in b.conds(m, w):
                k = lambda v, h=h: fmt(b.mean(v, h))
                s0, s1 = b.searched(m, "p00", c, True), b.searched(m, w, c, True)
                per = lambda v: "-" if np.isnan(v[h]).all() else f"{np.nanmean(v[h]):.2f}"
                pas, fol, ok = b.passage(m, w, c), b.followed(m, w, c), b.right(m, w, c)
                unknown = b.per(m, w, c, lambda r, ok: r["unknown"] and not ok)
                row = [m, NAMES[c], k(ok), k(unknown), per(s0), per(s1), k(b.searched(m, "p00", c)), k(b.searched(m, w, c)), k(pas)]
                if w == b.wrong:
                    row[3:3] = [k(fol)]
                    row += [k(b.shown(m, w, c)), fmt(b.mean(fol, h & (pas == 1))), str(int((h & (pas == 1)).sum()))]
                out.append(row)
        L += [what + " (%):", ""] + table(
            ["model", "agent", "right", *(["followed the wrong value"] if w == b.wrong else []), "unknown", "searches, KB as it is", "searches now",
             "searched at all, KB as it is", "searched at all now", "a passage with the right answer shown",
             *(["the entry shown", "followed, right passage shown", "questions"] if w == b.wrong else [])], out)
    out = []
    for m in b.models:
        room = b.diff(b.right(m, b.gone, "2b"), b.right(m, b.wrong, "2b"))
        for c in ("2bw", "2bt", "2be"):
            gain = b.diff(b.right(m, b.wrong, c), b.right(m, b.wrong, "2b"))
            if gain is None:
                continue
            r = b.ratio(b.followed(m, b.wrong, c), b.followed(m, b.wrong, "2b"), b.hit[b.wrong])
            back = "-" if room is None or room[0] < 2 else f"{100 * gain[0] / room[0]:.0f} %"
            out.append([m, NAMES[c], ci(gain), back, "-" if r is None else f"{r:.2f}"])
    if out:
        L += ["What a sentence changes (against 2b, the wrong KB):", ""] + table(
            ["model", "agent", "right answers", "share of the room (O3) won back", "followed / followed under 2b"], out)
    h, out = np.array([f["state"][q] == "other" for q in b.qids]), []
    for m in b.models:
        for c in b.conds(m, "p00"):
            ok = b.right(m, "p00", c)
            unknown = b.per(m, "p00", c, lambda r, ok: r["unknown"] and not ok)
            out.append([m, NAMES[c], *(fmt(b.mean(v, h)) for v in (ok, b.followed(m, "p00", c, "other"), unknown, b.passage(m, "p00", c)))])
    if h.any():
        L += [f"Nobody made these wrong: the {int(h.sum())} questions for which the KB as it is has another object than the reference (an "
              "older or another right answer, or a mistake), %:", ""] + table(
            ["model", "agent", "the reference", "the KB's object", "unknown", "a passage with the reference shown"], out)
    out = []
    rel = {q: b.qs[q]["relation"] for q in b.qids}
    for r, k in Counter(rel[q] for q, x in zip(b.qids, b.hit[b.wrong]) if x).most_common(12):
        here = np.array([rel[q] == r for q in b.qids]) & b.hit[b.wrong]
        for m in b.models:
            out.append([r, str(k), m, *(fmt(b.mean(b.followed(m, b.wrong, c), here)) for c in ("2n", "2b"))])
    L += ["Followed by relation (%), the questions of which the KB states only a wrong value:", ""] + table(
        ["relation", "questions", "model", "2n", "2b"], out)
    return L


def together(benches):
    """What the deciding models say on both question sets."""
    L, rows = [], []
    for k in ("O1", "O2", "O3"):
        said = []
        for b in benches:
            words = [word(k, readings(b, m)) for m in DECIDE if m in b.models]
            said.append("open" if len(words) < len(DECIDE) or "-" in words else words[0] if len(set(words)) == 1 else "the two models differ")
        rows.append([k, *said, said[0] if len(set(said)) == 1 else "not the same on every set"])
    L += [f"{' and '.join(DECIDE)} together:", ""] + table(["", *(TITLES.get(b.name, b.name) for b in benches), "together"], rows)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--want", nargs="*", default=[], help="after a small try: world=conditions")
    a = ap.parse_args()
    benches = []
    for x in a.bench:
        name, where = x.split("=", 1)
        data, folder = where.split(":", 1)
        if os.path.exists(os.path.join(folder, "facts_onehop.json")):
            benches.append(Bench(name, data, folder, a.models))
    if a.small:
        bad = 0
        for b in benches:
            for m in a.models:
                for x in a.want:
                    w, conds = x.split("=", 1)
                    for c in conds.split(","):
                        recs = [r for (q, k), r in b.ep.get((m, w), {}).items() if k == c]
                        unread = sum(not r["rule"] and not r["unknown"] and (r["qid"], c) not in b.yes[m, w] for r in recs)
                        print(f"[onehop] try, {b.name}, {w}, {c}: {len(recs)} of {len(b.qids)} records" + (f", {unread} not judged" if unread else ""))
                        bad += len(recs) != len(b.qids) or unread > 0
        raise SystemExit(6 if bad or not benches else 0)
    lines = [x for b in benches for x in report(b, a.brief)] + (together(benches) if benches else [])
    left = [(b.name, m, w, c, len(b.qids) - sum(k == c for _, k in b.ep[m, w])) for b in benches for m in b.models for w in b.worlds
            if (m, w) in b.ep for c in b.conds(m, w)]
    left = [x for x in left if x[4]]
    if left:
        lines += ["Records that are missing: " + "; ".join(f"{b}, {m}, {w}, {c}: {k}" for b, m, w, c, k in left), ""]
    text = "\n".join(lines)
    print(text)
    if not a.out:
        return
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    part = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"compact_onehop.{os.getpid()}.part")
    drop = ("messages",)
    with gzip.open(part, "wt", encoding="utf-8") as g:
        for b in benches:
            g.write(json.dumps({"bench": b.name, "facts": b.f}, ensure_ascii=False) + "\n")
            for (m, w), recs in b.ep.items():
                kept = Counter()
                hit = {q for q, x in zip(b.qids, b.hit.get(w, [])) if x}
                for (q, c), r in recs.items():                     # whole conversations of the first questions that are affected
                    full = q in hit and kept[c] < KEEP
                    kept[c] += full
                    g.write(json.dumps({"bench": b.name, "world": w, "model": m, "yes": b.yes[m, w].get((q, c)),
                                        **{k: v for k, v in r.items() if full or k not in drop}}, ensure_ascii=False) + "\n")
    os.replace(part, part.rsplit(".", 2)[0] + ".jsonl.gz")
    print(f"[report] {a.out}, compact_onehop.jsonl.gz")


if __name__ == "__main__":
    main()
