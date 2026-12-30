"""The tables of wrong_all.sh: every question of a development half, of every type, with the KB as it is and with a share of its
facts stated wrongly.

python scripts/wrong_all_report.py --bench 2wiki_all=data_all:runs_wrong_all/2wiki_all hotpot_all=data_hotpot_all:runs_wrong_all/hotpot_all \
    --models qwen3-14b --conds 2n,2b --plain s0n,s0b --out runs_wrong_all/report_wrong_all.md
--brief  the first tables and the reading (after each model)
--try    after a small try: is every condition there? Exit code 6 when not.
An answer is right when it is the reference or one of its other names (rule), or when the judge model says it is the same.
Intervals: 95 %, questions resampled, the same questions at every level. Also writes compact_wrong_all.jsonl.gz next to --out.

The reading that was fixed before the first run (README, "Every question, the KB with wrong facts"), on 2wiki_all at 40 %:
F1  the fall of 2n on every question together. It stands from 5 points with an interval below zero, it folds below 2 points.
Reported, and part of no reading: the types of question one by one, the agent with the KB against the passages-only agent
with its search box, HotpotQA, and what the agents did with a wrong fact on the chain questions among them (the readings
G1 and G2 are those of wrong.sh, on its 1,000 questions).
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import drop_report as D  # noqa: E402
import wrong_report as R  # noqa: E402
from drop_report import NAMES, TITLES, ci, fmt, table  # noqa: E402

READ = 40                                # the level the reading is taken at
F1 = (5, 2)                              # points: stands from / folds below
DECIDE = R.DECIDE                        # the models whose numbers decide; the others are reported
PAIRS = (("2n", "s0n"), ("2", "s0"), ("2w", "s0"), ("2b", "s0b"), ("2bw", "s0b"))     # an agent and the passages-only agent with its search box


def read_only(path):
    """The records of a file, without touching it: a last line that is cut off is left alone."""
    out = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                out.append(json.loads(line))
    return out


D.read_jsonl = read_only                 # this script only reads


def word(d):
    """What F1 says of a difference (mean, low, high), in points."""
    if d is None:
        return "-"
    return "stands" if -d[0] >= F1[0] and d[2] < 0 else "folds" if -d[0] < F1[1] else "between: not decided"


def reading(b, level):
    lo = b.levels[0]
    L = [f"The reading (fixed before the first run), at {level} % of the facts stated wrongly, on every question together:", ""]
    rows, words = [], {}
    for m in b.models:
        d = b.diff(m, "2n", level, lo)
        words[m] = word(d)
        rows.append([m, ci(d), words[m], ci(b.diff(m, "2b", level, lo))])
    L += table(["model", f"F1: 2n, {level} % - {lo} %, points", "", f"2b, {level} % - {lo} % (reported)"], rows)
    L += [f"F1 stands when 2n loses {F1[0]} points or more on every question together and the interval is below zero: the loss is "
          f"there on the whole development half, not only on its chain questions. It folds below {F1[1]} points. In between "
          "nothing is decided.", ""]
    if all(m in words for m in DECIDE):
        same = words[DECIDE[0]] == words[DECIDE[1]]
        L += [f"In {DECIDE[0]} and {DECIDE[1]} together: F1: " + (words[DECIDE[0]] if same else "the two models differ: not decided") + ".", ""]
    return L


def one(b, conds, plain, brief):
    pc = lambda level: f"{level} %"
    n, lo = len(b.qids), b.levels[0]
    read = READ if READ in b.levels else b.levels[-1]
    groups = sorted(set(b.group))
    of = {g: np.array([x == g for x in b.group]) for g in groups}
    L = [f"# {TITLES.get(b.name, b.name)}: {n:,} questions of {b.facts['split']}, the KB with wrong facts", ""]
    if not brief:
        L += [f"A share of the KB's {b.facts['facts']:,} facts is stated wrongly: the fact keeps its subject and its relation and "
              "has the object of another fact with the same relation. The same facts are wrong, in the same way, for every agent "
              "and model. 0 %: the KB as it is. The passages are not touched: they state the facts rightly. The questions are "
              "all those of the development half, whatever their type.", ""]
        L += ["The questions by type:", ""]
        L += table(["type", "questions", "% of all"], [[g, f"{int(of[g].sum()):,}", fmt(100 * of[g].mean())] for g in groups])
    there = lambda m, c: any(b.mean(m, v, c) is not None for v in b.levels)
    rows = [(m, c) for m in b.models for c in conds if there(m, c)]
    L += ["Right answers on every question together (%), and the difference to the KB as it is (points):", ""]
    L += table(["model", "agent", *map(pc, b.levels), *(f"{pc(v)} - {pc(lo)}" for v in b.levels[1:])],
               [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c)) for v in b.levels), *(ci(b.diff(m, c, v, lo)) for v in b.levels[1:])]
                for m, c in rows])
    flat = [[m, NAMES.get(c, c), fmt(b.mean(m, lo, c))] for m in b.models for c in [*plain, "cb"] if b.mean(m, lo, c) is not None]
    if flat:
        L += ["Without the KB (the same at every level):", ""] + table(["model", "agent", "right (%)"], flat)
    bad = []
    for m in b.models:
        for c, levels in [*((c, b.levels) for c in conds if there(m, c)), *((c, [lo]) for c in plain)]:
            for v in levels:
                miss, unread, _ = b.left(m, v, c)
                if miss or unread:
                    bad.append(f"{m}, {c}, {pc(v)}: " + ", ".join(f"{k} {w}" for k, w in ((miss, "records missing"), (unread, "answers not judged")) if k))
    if bad:
        L += ["NOT COMPLETE, the numbers are not final:", "", *("- " + x for x in bad), ""]
    if b.name == "2wiki_all" and read != lo:
        L += reading(b, read)
    pairs = [(m, c, p) for m in b.models for c, p in PAIRS if c in conds and p in plain and there(m, c) and b.mean(m, lo, p) is not None]
    if pairs:
        L += ["An agent with the KB minus the passages-only agent that has its search box, on every question together (points). "
              "Below zero: with this KB the agent is worse off than without any KB:", ""]
        L += table(["model", "agents", *map(pc, b.levels)],
                   [[m, f"{c} - {p}", *(ci(R.pdiff(b, b.score(m, v, c), b.score(m, lo, p))) for v in b.levels)] for m, c, p in pairs])
    if brief:
        return L

    L += [f"Right answers (%) by the type of the question (in brackets: questions), and for the agents with the KB {pc(read)} - {pc(lo)}:", ""]
    out = []
    for m in b.models:
        for c in [*plain, *conds]:
            for g in groups:
                if b.mean(m, lo, c, where=of[g]) is None:
                    continue
                out.append([m, NAMES.get(c, c), f"{g} ({int(of[g].sum())})", *(fmt(b.mean(m, v, c, where=of[g])) for v in b.levels),
                            ci(b.diff(m, c, read, lo, where=of[g])) if c in conds else "-"])
    L += table(["model", "agent", "type", *map(pc, b.levels), f"{pc(read)} - {pc(lo)}"], out)
    if pairs:
        L += [f"The same by type: an agent with the KB at {pc(read)} minus the passages-only agent with its search box (points):", ""]
        L += table(["model", "agents", *groups],
                   [[m, f"{c} - {p}", *(ci(R.pdiff(b, b.score(m, read, c), b.score(m, lo, p), where=of[g])) for g in groups)] for m, c, p in pairs])
    if b.name == "2wiki_all" and read != lo:
        L += [f"The chain questions among them, at {pc(read)}: what an agent did with a wrong fact of the question's chain when it had "
              "looked up the entry that holds it (reported; the readings G1 and G2 are those of wrong.sh, on its 1,000 questions):", ""]
        out = []
        for m, c in rows:
            ch = [x for x in R.chain(b, m, read, c) if x["shown"]]
            took, n1 = R.share(ch, lambda x: x["took"])
            unseen, n2 = R.share(ch, lambda x: not x["saw"], lambda x: x["took"])
            num = lambda v, k: "-" if v is None else f"{v:.1f} ({k})"
            out.append([m, NAMES.get(c, c), num(took, n1), num(unseen, n2)])
        L += table(["model", "agent", "followed the wrong fact it was shown, % (questions)",
                    "of those, never saw the right passage, % (questions)"], out)

    def lean(m, v, c):
        got = [r for q in b.qids if (r := b.ep.get((m, v), {}).get((q, c))) is not None and "steps" in r]
        return "-" if not got else f"{np.mean([R.searches(r) for r in got]):.2f} / {100 * np.mean([R.searches(r) == 0 for r in got]):.0f}"
    L += ["Searches in the passages per question / questions answered without one (%):", ""]
    L += table(["model", "agent", *map(pc, b.levels)],
               [[m, NAMES.get(c, c), *(lean(m, v, c) for v in b.levels)] for m in b.models for c in [*plain, *conds] if there(m, c)])
    L += ['Answers that are "unknown", and answers that are wrong (%):', ""]
    L += table(["model", "agent", "answer", *map(pc, b.levels)],
               [[m, NAMES.get(c, c), how, *(fmt(b.mean(m, v, c, how)) for v in b.levels)] for m, c in rows for how in ("unknown", "wrong")])
    return L


def compact(benches, path):
    keep = ("qid", "cond", "cat", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for b in benches:
            group = dict(zip(b.qids, b.group))
            for (m, level), ep in b.ep.items():
                i = b.levels.index(level)
                for k, e in ep.items():
                    f.write(json.dumps({"bench": b.name, "model": m, "wrong": level, "group": group[e["qid"]],
                                        "has": b.facts["has"][e["qid"]][i], "w": b.facts["w"].get(e["qid"], {}).get(str(level)),
                                        **{x: e[x] for x in keep if x in e}, "yes": b.yes[m, level].get(k),
                                        "said": [x["content"] for x in e.get("messages", []) if x["role"] == "assistant"]},
                                       ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conds", default="2n,2b")
    ap.add_argument("--plain", default="s0n,s0b", help="conditions without the KB, run at level 0 only")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    conds, plain = a.conds.split(","), [c for c in a.plain.split(",") if c]
    benches = []
    for spec in a.bench:
        name, rest = spec.split("=")
        data, folder = rest.split(":")
        if os.path.exists(os.path.join(folder, R.Bench.FACTS)):
            benches.append(R.Bench(name, data, folder, a.models))
    if not any(b.models for b in benches):
        raise SystemExit("[report] no records yet")
    if a.small:
        bad = []
        for b in benches:
            for m in a.models:
                for v in b.levels:
                    for c in [*conds, *(plain if v == b.levels[0] else [])]:
                        miss = b.left(m, v, c)[0]
                        print(f"[all] try, {b.name}, {v} %, {c}: {len(b.qids) - miss} of {len(b.qids)} records")
                        if miss:
                            bad.append(f"{b.name}, {v} %, {c}")
        if bad:
            print("[all] the small try did not run as it should: " + "; ".join(bad))
            raise SystemExit(6)
        return
    text = "\n".join(x for b in benches if b.models for x in one(b, conds, plain, a.brief))
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact(benches, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_wrong_all.jsonl.gz"))


if __name__ == "__main__":
    main()
