"""The tables of think.sh: with thinking on an agent hardly follows a wrong KB any more, and says "unknown" instead. Is what was
lost won back? Reads the records of think.sh and, without writing them, those of drop.sh, wrong.sh and why.sh.

python scripts/think_report.py --data data --runs runs_think --kb runs_drop/2wiki --why runs_why --models qwen3-14b qwen3-32b \
    --out runs_think/report_think.md
--brief  without the last tables;  --try after a small try: is every record there? Exit code 6 when not
The worlds: p00 the KB as it is, w40 40 % of its facts stated wrongly, p40 40 % deleted (a wrong fact that is found out is a missing
one, so this is the ceiling of any method that decides which source to follow). All on the same first questions of the sample.
The readings, fixed before the first run (README, "With thinking on, is it won back?"):
K1  the room with thinking on: 2b, 40 % deleted minus 40 % wrong. From 5 points, with an interval above zero, there is still
    something to win for a method that decides which source to follow; under 2 there is not
K2  the best of all five prompts with thinking on (2b, 2bw, 2bt, 2bg, 2btg) with 40 % wrong: the share it wins back of the room
    without thinking (2b, deleted minus wrong). From two thirds thinking and a sentence are enough, up to one third they are not.
    The best of five noisy numbers is a little too high, so the reading leans against a need for a method
K3  what thinking costs with the KB as it is: 2bg with thinking on minus 2b without. From -3 points up the cost was the offer to say
    "unknown", from -8 down thinking itself costs
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from drop_report import ci, fmt, table  # noqa: E402
from wrong_report import DECIDE, chain, searches  # noqa: E402

WORLDS, WHAT = ("p00", "p40", "w40"), {"p00": "KB as it is", "p40": "40 % deleted", "w40": "40 % wrong"}
NAMES = {"s0b": "passages only (s0b)", "2n": "the tools and no rule (2n)", "2b": "KB and passages in every step (2b)",
         "2bw": "2b, warned (2bw)", "2be": "2b told even-handedly, passages above the KB (2be)", "2bt": "2b told to go with the passage (2bt)",
         "2bg": "2b that has to answer (2bg)", "2btg": "2b told to go with the passage and that has to answer (2btg)"}
WITH = ("2b", "2bw", "2bt", "2bg", "2btg")               # K2: the best of these
B = 2000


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


class Mode:
    """Thinking on or off: the records of several folders on the same questions, in the shape wrong_report.chain reads."""

    def __init__(self, on, facts, qs, roots, models):
        self.on, self.facts, self.qs, self.qids = on, facts, qs, list(facts["has"])
        self.ep, self.yes, self.think, seen = {}, {}, {}, set(self.qids)
        for m in models:
            for w in WORLDS:
                k = (m, 40 if w == "w40" else w)
                self.ep[k], self.yes[k], self.think[k] = {}, {}, []
                for root in roots:
                    d = os.path.join(root, w, m)
                    if not os.path.exists(os.path.join(d, "run.json")):
                        continue
                    cfg = json.load(open(os.path.join(d, "run.json")))
                    if (cfg["questions"], cfg["split"], cfg["seed"], bool(cfg.get("flat"))) != (facts["questions"], facts["split"], facts["sample_seed"], True):
                        sys.exit(f"[report] {d} was made on other questions")
                    self.ep[k].update({(r["qid"], r["cond"]): r for r in read(os.path.join(d, "episodes.jsonl")) if r["qid"] in seen})
                    self.yes[k].update({(r["qid"], r["cond"]): r["yes"] for r in read(os.path.join(d, "judge.jsonl")) if r["qid"] in seen})
                    self.think[k] += read(os.path.join(d, "think.jsonl"))

    def letters(self, level):
        return [self.facts["has"][q][self.facts["levels"].index(level)] for q in self.qids]

    def per(self, m, w, c, of):
        k = (m, 40 if w == "w40" else w)
        out = np.full(len(self.qids), np.nan)
        for i, q in enumerate(self.qids):
            r = self.ep[k].get((q, c))
            if r is not None:
                ok = bool(r["rule"] or self.yes[k].get((q, c), False))
                out[i] = of(r, ok)
        return out

    def right(self, m, w, c):
        return self.per(m, w, c, lambda r, ok: ok)

    def unknown(self, m, w, c):
        return self.per(m, w, c, lambda r, ok: bool(r["unknown"]) and not ok)


def mean(v):
    return None if np.isnan(v).all() else float(100 * np.nanmean(v))


def diff(x, y, draws):
    d = 100 * (x - y)
    seen = ~np.isnan(d)
    if not seen.any():
        return None
    n = seen[draws].sum(1)
    boot = np.where(seen, d, 0)[draws].sum(1)[n > 0] / n[n > 0]
    return float(d[seen].mean()), *np.percentile(boot, [2.5, 97.5])


def readings(on, off, m, draws):
    k1 = diff(on.right(m, "p40", "2b"), on.right(m, "w40", "2b"), draws)
    room = diff(off.right(m, "p40", "2b"), off.right(m, "w40", "2b"), draws)
    base, gone = off.right(m, "w40", "2b"), off.right(m, "p40", "2b")
    got = {c: on.right(m, "w40", c) for c in WITH}
    won = {c: diff(v, base, draws) for c, v in got.items()}
    k2 = None
    if room and room[0] >= 2 and won["2bt"] and won["2btg"]:
        have = [c for c in WITH if won[c]]
        best = max(have, key=lambda c: won[c][0])
        at = lambda v: np.nanmean(v[draws], axis=1)
        space = at(gone) - at(base)                      # the best one is picked again in every draw
        boot = np.max([at(got[c]) for c in have], axis=0)[space > 0] - at(base)[space > 0]
        k2 = (won[best][0] / room[0], *np.percentile(boot / space[space > 0], [2.5, 97.5]), best)
    k3 = diff(on.right(m, "p00", "2bg"), off.right(m, "p00", "2b"), draws)
    say = {"K1": "-" if k1 is None else "room for a method" if k1[0] >= 5 and k1[1] > 0 else "no room" if k1[0] < 2 else "between",
           "K2": "-" if k2 is None else "enough" if k2[0] >= 2 / 3 else "not enough" if k2[0] <= 1 / 3 else "part of it",
           "K3": "-" if k3 is None else "it was the offer to say unknown" if k3[0] >= -3 else "thinking itself costs" if k3[0] <= -8 else "between"}
    return k1, room, won, k2, k3, say


def report(on, off, models, brief):
    n = len(on.qids)
    draws = np.random.default_rng(0).integers(0, n, (B, n))
    L = [f"# With thinking on, is it won back? 2WikiMultiHopQA, the first {n} questions with a chain of two facts", "",
         "Right answers / answers \"unknown\" (%):", ""]
    out = []
    for m in models:
        for c in NAMES:
            for mode in (off, on):
                v = [(mean(mode.right(m, w, c)), mean(mode.unknown(m, w, c))) for w in WORLDS]
                if any(x[0] is not None for x in v):
                    out.append([m, NAMES[c], "on" if mode.on else "off", *("-" if a is None else f"{a:.1f} / {u:.1f}" for a, u in v)])
    L += table(["model", "agent", "thinking", *(WHAT[w] for w in WORLDS)], out)
    L += ["The readings (README):", ""]
    out, all_ = [], {}
    for m in models:
        k1, room, won, k2, k3, say = readings(on, off, m, draws)
        all_[m] = say
        out.append([m, ci(k1), say["K1"], ci(room), "-" if k2 is None else f"{100 * k2[0]:.0f} % [{100 * k2[1]:.0f}, {100 * k2[2]:.0f}] ({k2[3]})", say["K2"], ci(k3), say["K3"]])
    L += table(["model", "K1: room with thinking on", "", "room without thinking", "K2: won back by the best prompt with thinking on", "",
                "K3: 2bg with thinking on - 2b without, KB as it is", ""], out)
    both = [all_[m] for m in DECIDE if m in all_]
    L += [f"{' and '.join(DECIDE)} together: " + "; ".join(
        f"{k}: " + ("open" if len(both) < 2 or any(x[k] == "-" for x in both) else both[0][k] if both[0][k] == both[1][k] else "the two models differ")
        for k in ("K1", "K2", "K3")) + ".", "", "40 % wrong: right answers with thinking on, minus 2b without thinking:", ""]
    out = []
    for m in models:
        _, room, won, *_ = readings(on, off, m, draws)
        for c, d in won.items():
            if d:
                out.append([m, NAMES[c], ci(d), "-" if not room or room[0] < 2 else f"{100 * d[0] / room[0]:.0f} %"])
    L += table(["model", "agent", "points", "of the room without thinking"], out)
    out = []
    for m in models:
        for w in WORLDS:
            shy = on.unknown(m, w, "2b") == 1
            if shy.any():
                k = lambda v: "-" if np.isnan(v[shy]).all() else f"{100 * np.nanmean(v[shy]):.1f}"
                out.append([m, WHAT[w], str(int(shy.sum())), k(on.right(m, w, "2bg")), k(on.unknown(m, w, "2bg")), k(off.right(m, w, "2b"))])
    L += ['What stands behind "unknown": the questions on which 2b with thinking on says it (%):', ""]
    L += table(["model", "world", "questions", "2bg with thinking on: right", "2bg with thinking on: unknown again", "2b without thinking: right"], out)
    if brief:
        return L
    out = []
    for m in models:
        for mode in (off, on):
            for c in NAMES:
                rows = [r for r in chain(mode, m, 40, c) if r["letter"] == "x"]
                if rows:
                    s = lambda f: f"{100 * np.mean([bool(f(r)) for r in rows]):.1f}"
                    wrong = lambda r: not (r["right"] or r["took"] or r["unknown"])
                    k = np.mean([searches(mode.ep[m, 40][r["q"], c]) for r in rows])
                    seen = [r for r in rows if r["shown"] and r["saw"]]
                    out.append([m, NAMES[c], "on" if mode.on else "off", str(len(rows)), s(lambda r: r["right"]), s(lambda r: r["took"]),
                                s(lambda r: r["unknown"] and not r["took"]), s(wrong), f"{k:.2f}", str(len(seen)),
                                "-" if not seen else f"{100 * np.mean([r['right'] for r in seen]):.1f}",
                                "-" if not seen else f"{100 * np.mean([r['took'] for r in seen]):.1f}"])
    L += ["The questions whose first wrong fact stands in the KB with a wrong value only, 40 % wrong (%):", ""]
    L += table(["model", "agent", "thinking", "questions", "right", "followed the wrong value", "unknown", "another wrong answer", "searches",
                "questions with both on the screen", "of these right", "of these followed"], out)
    out = [[m, WHAT[w], str(len(t)), f"{100 * np.mean([bool(x['thought']) for x in t]):.0f}", f"{100 * np.mean([x['cut'] for x in t]):.1f}",
            f"{np.mean([x['tokens'] or 0 for x in t]):.0f}"] for m in models for w in WORLDS for t in [on.think[m, 40 if w == 'w40' else w]] if t]
    L += ["The thoughts:", ""] + table(["model", "world", "turns", "with a thought (%)", "cut off (%)", "tokens a turn"], out)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--kb", help="the folder of drop.sh and wrong.sh for this benchmark (only read)")
    ap.add_argument("--why", help="the folder of why.sh (only read)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--want", nargs="*", default=[], help="after a small try: on:world=conditions, off:world=conditions")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    facts = json.load(open(os.path.join(a.runs, "facts_wrong.json"), encoding="utf-8"))
    qs = {q["qid"]: q for q in read(os.path.join(a.data, "questions.jsonl")) if q["qid"] in facts["has"]}
    why = lambda name: [os.path.join(a.why, name)] if a.why else []
    on = Mode(True, facts, qs, why("2wiki_think") + [os.path.join(a.runs, "on")], a.models)
    off = Mode(False, facts, qs, ([a.kb] if a.kb else []) + why("2wiki") + [os.path.join(a.runs, "off")], a.models)
    if a.small:
        bad = 0
        for x in a.want:
            mode, rest = x.split(":", 1)
            w, conds = rest.split("=", 1)
            for m in a.models:
                for c in conds.split(","):
                    got = int((~np.isnan((on if mode == "on" else off).right(m, w, c))).sum())
                    print(f"[think] try, thinking {mode}, {WHAT[w]}, {c}: {got} of {len(on.qids)} records")
                    bad += got != len(on.qids)
        t = [x for v in on.think.values() for x in v]
        has = 100 * np.mean([bool(x["thought"]) for x in t]) if t else 0
        print(f"[think] try: a thought in {has:.0f} % of {len(t)} turns")
        raise SystemExit(6 if bad or has < 50 else 0)
    text = "\n".join(report(on, off, a.models, a.brief))
    print(text)
    if not a.out:
        return
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    path = os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_think.jsonl.gz")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as g:
        g.write(json.dumps({"facts": facts}, ensure_ascii=False) + "\n")
        for mode in (off, on):
            for (m, w), ep in mode.ep.items():
                for (q, c), r in ep.items():
                    if c in NAMES:
                        g.write(json.dumps({"thinking": mode.on, "model": m, "world": "w40" if w == 40 else w, "yes": mode.yes[m, w].get((q, c)), **r},
                                           ensure_ascii=False) + "\n")
                for t in mode.think[m, w]:
                    g.write(json.dumps({"thought_of": m, "world": "w40" if w == 40 else w, **t}, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {a.out}, {path}: {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
