"""The tables of onehop_think.sh. On 2WikiMultiHopQA two things together halved what a wrong KB costs: one tool that hands back the KB's
entry and the passages in one answer (2b), and a model that thinks before every turn. Do they on PopQA and SimpleQuestions?

python scripts/onehop_think_report.py --bench popqa=data_popqa:runs_onehop/popqa:runs_onehop_think/popqa \
    simpleq=data_simpleq:runs_onehop/simpleq:runs_onehop_think/simpleq --models qwen3-14b qwen3-32b --out runs_onehop_think/report_onehop_think.md
--ready    only say whether the records of onehop.sh are there that this job is held against (--n: of so many questions). Exit code 5
           when not
--try      after a small try: is every record there, read by the judge, and did the model think? Exit code 6 when not

Thinking off: the records of onehop.sh, read and never written. Thinking on: the records of this job. All rows of a table are over
the same questions: those that every one of its rows has in both worlds, the KB as it is (p00) and with 40 % of its facts stated
wrongly (w40). An answer that the judge has not read yet counts as missing, not as wrong. Intervals: 95 %, questions resampled.

THE FALL of an agent, in points: right answers with the KB as it is minus right answers with 40 % of its facts stated wrongly.
  the ordinary agent   2n, thinking off: a tool for the KB, a tool for the passages, no word on which to use
  the fix              2b, thinking on
The readings, fixed before the first run (README, "Does the fix carry over?"):
H1  the fall of the fix / the fall of the ordinary agent. Up to two thirds, and the interval of the difference above zero: it works
    here too. Above five sixths it does not
H2  right answers with the KB as it is, the fix minus the ordinary agent. From -3 points the fix is free, under -5 it has a price
H3  the fall of each half alone (2n with thinking, 2b without) minus the fall of the fix. Both 3 points or more, with intervals above
    zero: it takes both halves. One of them under 1 point: that half alone does as much
They count when the whole sample has been run (98 % of it, should a few questions fail). Before that they are a look.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import onehop_think_run as texts  # noqa: E402
import think_run  # noqa: E402
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402
from onehop_report import DECIDE, KEEP, TITLES, Bench, read  # noqa: E402
from report import ci, fmt, table  # noqa: E402

for more in (why_run.NEW, think_run.NEW, texts.NEW):
    prompts.CONDITIONS.update(more)
NAMES = {"2n": "two tools (2n)", "2b": "KB and passages together (2b)", "2ng": "2n that has to answer (2ng)", "2bg": "2b that has to answer (2bg)",
         "2w": "two tools, the KB first, warned (2w)", "2t": "two tools, the KB first, told to check and to go with the passage (2t)",
         "2bw": "2b, warned (2bw)", "2bt": "2b told to go with the passage (2bt)"}
MAIN = (("2n", False), ("2n", True), ("2b", False), ("2b", True))
BASE, FIX = ("2n", False), ("2b", True)
AGAINST = {"2ng": "2n", "2w": "2n", "2t": "2n", "2bg": "2b", "2bw": "2b", "2bt": "2b"}       # MORE=...: the agent each is held against
FEW = 50                                 # under this many common questions a model is not shown


class Pair:
    """One question set: the runs with thinking off and with thinking on, question by question."""

    def __init__(self, name, data, off, on, models):
        self.name, self.models = name, models
        self.off, self.on = Bench(name, data, off, models), Bench(name, data, on, models)
        same = ("level", "wrong_seed", "drop_seed", "split", "n", "sample_seed", "questions", "has", "wrong")
        bad = [k for k in same if self.off.f[k] != self.on.f[k]]
        if bad or self.off.qids != self.on.qids:
            sys.exit(f"[report] {off} and {on} are not about the same questions and the same KB: {', '.join(bad) or 'another order'}")
        self.wrong, self.level, self.qids = self.on.wrong, self.on.f["level"], self.on.qids
        for b, folder, think in ((self.off, off, False), (self.on, on, True)):
            for m, w in b.ep:
                cfg = json.load(open(os.path.join(folder, w, m, "run.json")))
                if ("+think" in cfg["prompts"]) != think:
                    sys.exit(f"[report] {folder}/{w}/{m}: thinking should be {'on' if think else 'off'} there, and is not")
        self.kept = {}

    def side(self, think):
        return self.on if think else self.off

    def right(self, m, agent, think, world):
        """1 or 0 for every question; nan without a record, or as long as the judge has not read it."""
        at = m, agent, think, world
        if at not in self.kept:
            b, out = self.side(think), np.full(len(self.qids), np.nan)
            ep, yes = b.ep.get((m, world), {}), b.yes.get((m, world), {})
            for i, q in enumerate(self.qids):
                r = ep.get((q, agent))
                if r is not None and (r["rule"] or r["unknown"] or (q, agent) in yes):
                    out[i] = bool(r["rule"] or yes.get((q, agent), False))
            self.kept[at] = out
        return self.kept[at]

    def common(self, m, cells):
        """The questions that all these agents have in both worlds."""
        out = np.ones(len(self.qids), bool)
        for agent, think in cells:
            for w in ("p00", self.wrong):
                out &= ~np.isnan(self.right(m, agent, think, w))
        return out

    def fall(self, m, cell):
        return self.right(m, *cell, "p00") - self.right(m, *cell, self.wrong)

    def whole(self, n):
        return n >= 0.98 * len(self.qids)


def pct(v, where):
    v = v[where]
    return "-" if not len(v) or np.isnan(v).all() else f"{100 * np.nanmean(v):.1f}"


def readings(p, m):
    """None when too few questions are there yet."""
    where = p.common(m, MAIN)
    n = int(where.sum())
    if n < FEW:
        return None
    b, zero = p.on, np.zeros(len(p.qids))
    base, fix = p.fall(m, BASE), p.fall(m, FIX)
    r = {"n": n, "where": where, "base": b.diff(base, zero, where), "fix": b.diff(fix, zero, where), "less": b.diff(base, fix, where),
         "price": b.diff(p.right(m, *FIX, "p00"), p.right(m, *BASE, "p00"), where),
         "gain": b.diff(p.right(m, *FIX, p.wrong), p.right(m, *BASE, p.wrong), where),
         "thinking alone": b.diff(p.fall(m, ("2n", True)), fix, where), "the tool alone": b.diff(p.fall(m, ("2b", False)), fix, where)}
    r["ratio"] = r["fix"][0] / r["base"][0] if r["base"][0] > 0 else None
    # the share of wrong facts from which the fix has more right answers, on the straight lines through the two worlds
    r["from"] = 0.0 if r["price"][0] >= 0 else None if r["less"][0] <= 0 else p.level * -r["price"][0] / r["less"][0]
    return r


def word(k, r):
    if k == "H1":
        if r["base"][0] < 5:
            return "no fall to shrink"
        return "works here too" if r["ratio"] <= 2 / 3 and r["less"][1] > 0 else "does not" if r["ratio"] > 5 / 6 else "between"
    if k == "H2":
        v = r["price"][0]
        return "free" if v >= -3 else "has a price" if v < -5 else "between"
    alone = [h for h in ("thinking alone", "the tool alone") if r[h][0] < 1]
    if alone:
        return " and ".join(alone) + (" do" if len(alone) > 1 else " does") + " as much"
    return "it takes both halves" if all(r[h][0] >= 3 and r[h][1] > 0 for h in ("thinking alone", "the tool alone")) else "between"


def tokens(p, m, agent):
    """(completion tokens a question, thoughts that were cut off in %) of an agent with thinking on, over both worlds."""
    used = cut = turns = episodes = 0
    for w in ("p00", p.wrong):
        folder = os.path.join(p.on.folder, w, m)
        if not os.path.exists(os.path.join(folder, "run.json")):
            continue
        topk = json.load(open(os.path.join(folder, "run.json")))["topk"]
        mine = hashlib.sha1(texts.system(agent, topk).encode()).hexdigest()[:8]
        if (m, w) not in p.kept:
            by = {}
            for x in read(os.path.join(folder, "think.jsonl")):
                t = by.setdefault(x["sys"], [0, 0, 0])
                t[0] += x["tokens"] or 0
                t[1] += bool(x["cut"])
                t[2] += 1
            p.kept[m, w] = by
        t = p.kept[m, w].get(mine, (0, 0, 0))
        used, cut, turns = used + t[0], cut + t[1], turns + t[2]
        episodes += sum(c == agent for _, c in p.on.ep.get((m, w), {}))
    return (used / episodes, 100 * cut / turns) if episodes and turns else None


def report(p):
    lv, N, w = p.level, len(p.qids), p.wrong
    L = [f"# {TITLES.get(p.name, p.name)}: does the fix carry over? {N:,} questions, the KB as it is and {lv} % of its facts stated wrongly", ""]
    said = {m: readings(p, m) for m in p.models}
    for m, r in said.items():
        if r is None:
            L.append(f"{m}: not there yet")
        elif not p.whole(r["n"]):
            L.append(f"{m}: {r['n']:,} of {N:,} questions so far. A LOOK, NOT THE VERDICT")
        else:
            L.append(f"{m}: {r['n']:,} questions. The readings count")
    said = {m: r for m, r in said.items() if r is not None}
    L.append("")
    if not said:
        return L, {}
    out = []
    for m, r in said.items():
        q = r["where"]
        for cell in MAIN:
            what = " = the ordinary agent" if cell == BASE else " = the fix" if cell == FIX else ""
            out.append([m, NAMES[cell[0]] + what, "on" if cell[1] else "off", pct(p.right(m, *cell, "p00"), q), pct(p.right(m, *cell, w), q),
                        ci(p.on.diff(p.fall(m, cell), np.zeros(N), q)), "-" if cell == BASE else ci(p.on.diff(p.fall(m, BASE), p.fall(m, cell), q))])
        for c in ("s0n", "s0b"):
            v = p.right(m, c, False, "p00")
            if not np.isnan(v[q]).any():
                out.append([m, f"no KB, passages only ({c})", "off", pct(v, q), pct(v, q), "+0.0", "-"])
    L += ["Right answers (%) and the fall (points):", ""] + table(
        ["model", "agent", "thinking", "KB as it is", f"{lv} % wrong", "the fall", "less than the fall of the ordinary agent by"], out)
    out = []
    for m, r in said.items():
        pays = "never" if r["from"] is None else "0 %" if r["from"] == 0 else f"{r['from']:.0f} %" if r["from"] <= 100 else "over 100 %"
        out.append([m, "-" if r["ratio"] is None else f"{r['ratio']:.2f}", word("H1", r), ci(r["price"]), word("H2", r), pays, ci(r["thinking alone"]),
                    ci(r["the tool alone"]), word("H3", r), ci(r["gain"])])
    L += ["The readings (README):", ""] + table(
        ["model", "H1: fall of the fix / of the ordinary agent", "", "H2: KB as it is, the fix minus the ordinary agent", "",
         "it pays from this share of wrong facts", "H3: fall of thinking alone minus the fix", "fall of the tool alone minus the fix", "",
         f"{lv} % wrong, the fix minus the ordinary agent"], out)
    out = []
    for m, r in said.items():
        for agent, think in MAIN:
            b = p.side(think)
            h = b.hit[w] & r["where"]
            shown, text, fol = b.shown(m, w, agent) == 1, b.passage(m, w, agent) == 1, b.followed(m, w, agent)
            unknown = b.per(m, w, agent, lambda x, ok: x["unknown"] and not ok)
            both = h & shown & text
            out.append([m, NAMES[agent], "on" if think else "off", str(int(h.sum())), pct(p.right(m, agent, think, "p00"), h),
                        pct(p.right(m, agent, think, w), h), pct(fol, h), pct(unknown, h), pct(b.searched(m, "p00", agent), h),
                        pct(b.searched(m, w, agent), h), pct(fol, h & shown), f"{pct(shown.astype(float), h)}", f"{pct((shown & text).astype(float), h)}",
                        f"{pct(fol, both)} ({int(both.sum())})"])
    L += ["The questions of which the KB states only a wrong value (%):", ""] + table(
        ["model", "agent", "thinking", "questions", "right, KB as it is", "right now", "followed the wrong value", "unknown", "searched at all, KB as it is",
         "searched at all now", "followed, of those that saw the wrong value", "saw the wrong value", "saw it and a passage with the right one",
         "followed, of those that saw both (questions)"], out)
    out = []
    for m, r in said.items():
        q = r["where"]
        for agent, think in MAIN:
            b, t = p.side(think), tokens(p, m, agent) if think else None
            per = lambda f: np.concatenate([b.per(m, x, agent, f)[q] for x in ("p00", w)])
            out.append([m, NAMES[agent], "on" if think else "off", f"{np.nanmean(per(lambda x, ok: x['turns'])):.2f}",
                        f"{np.nanmean(per(lambda x, ok: sum(s in ('search', 'find') for s in x['steps']))):.2f}",
                        f"{100 * np.nanmean(per(lambda x, ok: x['unknown'] and not ok)):.1f}", "-" if t is None else f"{t[0]:,.0f}", "-" if t is None else f"{t[1]:.1f}"])
    L += ["What it costs, both worlds together:", ""] + table(
        ["model", "agent", "thinking", "turns a question", "searches a question", "unknown (%)", "tokens written a question", "thoughts cut off (%)"], out)
    out = []
    for m in said:
        for c, base in AGAINST.items():
            q = p.common(m, ((c, True), (base, True)))
            if q.sum() < FEW:
                continue
            row = [m, NAMES[c], base, str(int(q.sum()))]
            for x in ("p00", w):
                mine, its = p.right(m, c, True, x), p.right(m, base, True, x)
                row += [pct(mine, q), ci(p.on.diff(mine, its, q))]
            unknown = [pct(p.on.per(m, w, k, lambda r, ok: r["unknown"] and not ok), q) for k in (c, base)]
            out.append(row + [ci(p.on.diff(p.fall(m, (c, True)), np.zeros(N), q)),
                              ci(p.on.diff(p.fall(m, (base, True)), p.fall(m, (c, True)), q)), " / ".join(unknown)])
    if out:
        L += ["More agents, all with thinking on (part of no reading):", ""] + table(
            ["model", "agent", "held against", "questions", "KB as it is", "minus the other", f"{lv} % wrong", "minus the other", "the fall",
             "less than the fall of the other by", f"unknown, {lv} % wrong: it / the other"], out)
    return L, said


def together(pairs, said):
    rows = []
    for k in ("H1", "H2", "H3"):
        words = []
        for p in pairs:
            mine = [word(k, said[p.name][m]) for m in DECIDE if m in said[p.name] and p.whole(said[p.name][m]["n"])]
            words.append("open" if len(mine) < len(DECIDE) else mine[0] if len(set(mine)) == 1 else "the two models differ")
        rows.append([k, *words, words[0] if len(set(words)) == 1 else "not the same on every set"])
    return [f"{' and '.join(DECIDE)} together (open: not every question has been run):", ""] + table(
        ["", *(TITLES.get(p.name, p.name) for p in pairs), "together"], rows)


def small_try(name, data, folder, models, want):
    """After the small try: every record is there and read, and the thoughts were written."""
    b, bad = Bench(name, data, folder, models), 0
    for m in models:
        for x in want:
            w, conds = x.split("=", 1)
            for c in conds.split(","):
                recs = [r for (_, k), r in b.ep.get((m, w), {}).items() if k == c]
                unread = sum(not r["rule"] and not r["unknown"] and (r["qid"], c) not in b.yes[m, w] for r in recs)
                print(f"[think1] try, {name}, {w}, {c}: {len(recs)} of {len(b.qids)} records" + (f", {unread} not judged" if unread else ""))
                bad += len(recs) != len(b.qids) or unread > 0
            turns = read(os.path.join(folder, w, m, "think.jsonl"))
            thought = sum(bool(t["thought"]) for t in turns)
            if thought < 0.5 * max(len(turns), 1):
                print(f"[think1] try, {name}, {w}: only {thought} of {len(turns)} turns have a thought: the server does not switch thinking on")
                bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs with thinking off:runs with thinking on")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--ready", action="store_true")
    ap.add_argument("--n", type=int, help="with --ready: the questions of each set")
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--want", nargs="*", default=[], help="after a small try: world=conditions")
    a = ap.parse_args()
    specs = []
    for x in a.bench:
        name, where = x.split("=", 1)
        specs.append((name, *where.split(":", 2)))
    if a.small:
        raise SystemExit(6 if sum(small_try(name, data, on, a.models, a.want) for name, data, _, on in specs) else 0)
    if a.ready:
        bad = 0
        for name, data, off, _ in specs:
            if not os.path.exists(os.path.join(off, "facts_onehop.json")):
                print(f"[think1] {off}: nothing there. Run onehop.sh first")
                bad += 1
                continue
            b = Bench(name, data, off, a.models)
            if a.n and a.n != b.f["n"]:
                print(f"[think1] {off} is about {b.f['n']:,} questions and this job was asked for {a.n:,}: give both the same N")
                bad += 1
                continue
            for m in a.models:
                for w in ("p00", b.wrong):
                    for c in ("2n", "2b"):
                        yes = b.yes.get((m, w), {})
                        k = sum(c == x and (r["rule"] or r["unknown"] or (q, x) in yes) for (q, x), r in b.ep.get((m, w), {}).items())
                        if k < 0.98 * len(b.qids):
                            print(f"[think1] {off}/{w}/{m}, {c}: {k:,} of {len(b.qids):,} judged answers. Run onehop.sh for them first")
                            bad += 1
            print(f"[think1] thinking off, {name}: {len(b.qids):,} questions, {b.f['level']} % of the facts wrong" + ("" if bad else ", complete"))
        raise SystemExit(5 if bad else 0)
    pairs, said, lines = [], {}, []
    for name, data, off, on in specs:
        if all(os.path.exists(os.path.join(d, "facts_onehop.json")) for d in (off, on)):
            p = Pair(name, data, off, on, a.models)
            L, said[name] = report(p)
            pairs.append(p)
            lines += L
    if not pairs:
        sys.exit("[report] nothing to report yet")
    lines += together(pairs, said)
    text = "\n".join(lines)
    print(text)
    if not a.out:
        return
    folder = os.path.dirname(os.path.abspath(a.out))
    part = f"{a.out}.{os.getpid()}.part"                       # two jobs may write the report: put in place whole
    with open(part, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.replace(part, a.out)
    part = os.path.join(folder, f"compact_onehop_think.{os.getpid()}.part")
    with gzip.open(part, "wt", encoding="utf-8") as g:
        for p in pairs:
            g.write(json.dumps({"bench": p.name, "facts": p.on.f}, ensure_ascii=False) + "\n")
            for think, b in ((False, p.off), (True, p.on)):
                for (m, w), recs in b.ep.items():
                    if w not in ("p00", p.wrong):
                        continue
                    kept, hit = Counter(), {q for q, x in zip(p.qids, b.hit[p.wrong]) if x}
                    for (q, c), r in recs.items():             # whole conversations of the first affected questions, thinking on
                        if c not in (NAMES if think else dict(MAIN)):
                            continue
                        full = think and q in hit and kept[c] < KEEP
                        kept[c] += full
                        g.write(json.dumps({"bench": p.name, "thinking": think, "world": w, "model": m, "yes": b.yes[m, w].get((q, c)),
                                            **{k: v for k, v in r.items() if full or k != "messages"}}, ensure_ascii=False) + "\n")
    os.replace(part, os.path.join(folder, "compact_onehop_think.jsonl.gz"))
    print(f"[report] {a.out}, compact_onehop_think.jsonl.gz")


if __name__ == "__main__":
    main()
