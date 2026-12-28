"""The tables of lost.sh.

python scripts/lost_report.py --bench hotpot=data_lost/hotpot:runs_lost/hotpot 2wiki=... musique=... --models qwen3-14b qwen3-32b \\
    [--out runs_lost/report.md] [--brief]

What is read from them was fixed before the first run:
  (a) the problem, whole questions: with every passage of the question gone, the agent is right at least 10 points less often
      than the same model without any tool (closed book).
  (b) the problem, one hop: on the questions whose missing fact the model knows when asked for it alone, the agent is right
      at least 15 points less often than with all passages there. H: right with all passages, L: right with the passage gone.
  fold 1  one sentence is enough: the condition with the sentence wins back at least two thirds of the loss, and wrong answers
          in that world do not go up by more than 3 points.
  fold 2  choosing between two answers is enough: taking the right one of the closed-book answer and the agent's answer (A)
          wins back at least two thirds of H - L. Methods for that choice exist.
Questions that offer a choice (yes/no, one of two names) are counted apart: a guess is right half of the time there, so the
closed-book number says little. A cell has fewer than 30 questions: its line is marked with (few).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import lost  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402

PROBLEM_ALL, PROBLEM_HOP, CLOSES, MORE_WRONG, FEW = 10.0, 15.0, 2 / 3, 3.0, 30


def load(data, run):
    q = {r["qid"]: r for r in read_jsonl(os.path.join(data, "questions.jsonl"))}
    yes = {(r["kind"], r["qid"], r["cond"], r["world"], r["hop"]): r["yes"] for r in read_jsonl(os.path.join(run, "judge.jsonl"))}
    right = lambda r, k: not r["unknown"] and (r["rule"] or yes.get(k, False))
    cb = {r["qid"]: right(r, ("cb", r["qid"], None, None, None)) for r in read_jsonl(os.path.join(run, "closed.jsonl"))}
    knows = {(r["qid"], r["hop"]): right(r, ("probe", r["qid"], None, None, r["hop"])) for r in read_jsonl(os.path.join(run, "probes.jsonl"))}
    ep = {}
    for r in read_jsonl(os.path.join(run, "episodes.jsonl")):
        ep[r["qid"], r["cond"], r["world"]] = {
            "v": lost.verdict(r, yes.get(("ep", r["qid"], r["cond"], r["world"], None), False)), "shown": r["shown"],
            "saw": r["saw"], "finish": r["finish"]}
    return {"q": q, "cb": cb, "knows": knows, "ep": ep, "judged": os.path.exists(os.path.join(run, "judge.json")),
            "conds": sorted({c for _, c, _ in ep}), "worlds": [w for w in lost.WORLDS if any(k[2] == w for k in ep)]}


def share(R, qids, cond, world, what="right"):
    """(percent, n) of these questions with this verdict; None when nothing was run."""
    got = [R["ep"][i, cond, world]["v"] for i in qids if (i, cond, world) in R["ep"]]
    return (100 * sum(v == what for v in got) / len(got), len(got)) if got else (None, 0)


def f(x, sign=False):
    return "-" if x is None else f"{x:+.1f}" if sign else f"{x:.1f}"


def cell(R, qids, cond, world):
    r, u, w = (share(R, qids, cond, world, v)[0] for v in ("right", "unknown", "wrong"))
    return "-" if r is None else f"{r:.1f} / {u:.1f} / {w:.1f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def by_world(name, runs, choice):
    """Right / unknown / wrong in every world, and the closed-book number."""
    rows = []
    for tag, R in runs:
        ids = [i for i in R["cb"] if R["q"][i]["choice"] == choice]
        if not ids:
            continue
        cb = 100 * sum(R["cb"][i] for i in ids) / len(ids)
        for c in R["conds"]:
            rows.append([tag, c, len(ids), f(cb), *(cell(R, ids, c, w) for w in lost.WORLDS)])
    if not rows:
        return []
    kind = "questions that offer a choice" if choice else "questions with an open answer"
    return [f"**{name}, {kind}** (right / unknown / wrong, % of the questions)", "",
            *table(["model", "condition", "n", "closed book", *lost.WORLDS], rows), ""]


def cut_hop(q, world):
    return 0 if world == "lost_first" else len(q["hops"]) - 1


def one_hop(name, runs):
    """The questions whose missing fact the model knows: H, L, S, A and what closes the loss. Returns (lines, flags)."""
    rows, flags = [], []
    for tag, R in runs:
        main = [i for i in R["cb"] if not R["q"][i]["choice"]]
        if not R["knows"]:
            continue
        for w in ("lost_first", "lost_last"):
            asked = [i for i in main if (i, cut_hop(R["q"][i], w)) in R["knows"]]
            K = [i for i in asked if R["knows"][i, cut_hop(R["q"][i], w)]]
            H, n = share(R, K, "free", "clean")
            L, _ = share(R, K, "free", w)
            S, _ = share(R, K, "free_fallback", w)
            A = None if L is None else 100 * sum(R["cb"][i] or R["ep"][i, "free", w]["v"] == "right" for i in K if (i, "free", w) in R["ep"]) / max(1, n)
            loss = None if H is None or L is None else H - L
            part = lambda x: None if x is None or loss is None or loss <= 0 else (x - L) / loss
            w1 = share(R, main, "free_fallback", w, "wrong")[0]
            w0 = share(R, main, "free", w, "wrong")[0]
            more = None if w1 is None or w0 is None else w1 - w0
            few = " (few)" if n < FEW else ""
            rows.append([tag, w + few, f(100 * len(K) / len(asked)) if asked else "-", n, f(H), f(L), f(S), f(A), f(loss, True),
                         "-" if part(S) is None else f"{100 * part(S):.0f}%", f(more, True), "-" if part(A) is None else f"{100 * part(A):.0f}%"])
            if loss is not None and n >= FEW:
                flags.append({"bench": name, "model": tag, "world": w, "loss": loss, "problem": loss >= PROBLEM_HOP,
                              "fold1": None if part(S) is None or more is None else part(S) >= CLOSES and more <= MORE_WRONG,
                              "fold2": None if part(A) is None else part(A) >= CLOSES})
    if not rows:
        return [], flags
    head = ["model", "passage gone", "knows the fact %", "n", "H all there", "L gone", "S gone + sentence", "A closed book or L",
            "H - L", "the sentence closes", "wrong answers, all questions", "choosing an answer closes"]
    return [f"**{name}, open answers, questions whose missing fact the model knows when asked for it alone**", "", *table(head, rows), ""], flags


def whole(name, runs):
    """Every passage gone, against the closed book. Returns (lines, flags)."""
    rows, flags = [], []
    for tag, R in runs:
        main = [i for i in R["cb"] if not R["q"][i]["choice"]]
        if not main:
            continue
        cb = 100 * sum(R["cb"][i] for i in main) / len(main)
        L, n = share(R, main, "free", "lost_all")
        S, _ = share(R, main, "free_fallback", "lost_all")
        w0, w1 = (share(R, main, c, "lost_all", "wrong")[0] for c in ("free", "free_fallback"))
        gap = None if L is None else cb - L
        part = None if S is None or gap is None or gap <= 0 else (S - L) / gap
        more = None if w1 is None or w0 is None else w1 - w0
        rows.append([tag, n, f(cb), f(L), f(gap, True), f(S), "-" if part is None else f"{100 * part:.0f}%", f(more, True)])
        if gap is not None:
            flags.append({"bench": name, "model": tag, "world": "lost_all", "loss": gap, "problem": gap >= PROBLEM_ALL,
                          "fold1": None if part is None or more is None else part >= CLOSES and more <= MORE_WRONG, "fold2": None})
    head = ["model", "n", "closed book", "every passage gone", "closed book - gone", "gone + sentence", "the sentence closes", "wrong answers"]
    return ([f"**{name}, open answers, every passage of the question gone**", "", *table(head, rows), ""] if rows else []), flags


def checks(name, runs):
    rows = []
    for tag, R in runs:
        main = [i for i in R["cb"] if not R["q"][i]["choice"]]
        clean = [R["ep"][i, "free", "clean"] for i in main if (i, "free", "clean") in R["ep"]]
        if not clean:
            continue
        met = 100 * sum(all(s is not None for s in e["saw"]) for e in clean) / len(clean)
        leak = []
        for w in ("lost_first", "lost_last", "lost_all"):
            e = [R["ep"][i, "free", w] for i in main if (i, "free", w) in R["ep"]]
            leak.append(f(100 * sum(x["shown"] for x in e) / len(e)) if e else "-")
        ends = [e for k, e in R["ep"].items() if k[1] == "free"]
        rows.append([tag, f(met), *leak, f(100 * sum(e["finish"] == "budget" for e in ends) / len(ends)),
                     f(100 * sum(e["finish"] in ("format", "context") for e in ends) / len(ends))])
    head = ["model", "clean: every passage of the question was shown %", "lost_first: the answer was shown anyway %", "lost_last %", "lost_all %",
            "ended at the tool budget %", "ended on a format error or a full context %"]
    return [f"**{name}, checks** (condition free, open answers)", "", *table(head, rows), ""] if rows else []


def reading(flags):
    def count(rows, key):
        got = [r[key] for r in rows if r[key] is not None]
        return f"{sum(got)} of {len(got)}" if got else "nothing to count"
    a, b = [r for r in flags if r["world"] == "lost_all"], [r for r in flags if r["world"] != "lost_all"]
    best = {}
    for r in b:                         # per benchmark and model, the world with the larger loss
        k = (r["bench"], r["model"])
        if k not in best or r["loss"] > best[k]["loss"]:
            best[k] = r
    out = ["**What the fixed rules say** (cells: benchmark x model)", "",
           f"- (a) every passage gone, at least {PROBLEM_ALL:.0f} points under the closed book: {count(a, 'problem')} cells",
           f"- (b) one passage gone, at least {PROBLEM_HOP:.0f} points lost on the questions whose fact the model knows: "
           f"{count(list(best.values()), 'problem')} cells (the world with the larger loss in each)",
           f"- fold 1, the sentence is enough: {count(a, 'fold1')} cells for every passage gone, {count(list(best.values()), 'fold1')} for one passage gone",
           f"- fold 2, choosing an answer is enough: {count(list(best.values()), 'fold2')} cells", "",
           "The problem stands when (a) or (b) holds in every cell. The topic is dropped when fold 1 or fold 2 holds in every cell that has "
           "the problem; when they hold in some cells only, the problem is one of those models or benchmarks and is judged again.", ""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True, help="folder names of the models")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true", help="only the first table")
    a = ap.parse_args()
    lines, flags, unjudged = ["# Passages taken away", ""], [], False
    for spec in a.bench:
        name, _, rest = spec.partition("=")
        data, _, folder = rest.partition(":")
        runs = [(m, load(data, os.path.join(folder, m))) for m in a.models if os.path.exists(os.path.join(folder, m, "closed.jsonl"))]
        runs = [(m, R) for m, R in runs if R["cb"]]
        if not runs:
            continue
        unjudged |= any(not R["judged"] for _, R in runs)
        lines += by_world(name, runs, False)
        if a.brief:
            continue
        lines += by_world(name, runs, True)
        part, got = whole(name, runs)
        lines, flags = lines + part, flags + got
        part, got = one_hop(name, runs)
        lines, flags = lines + part, flags + got
        lines += checks(name, runs)
    if unjudged:
        lines.insert(2, "No judge has read some of these runs yet: there, an answer counts as right only when it is the reference by rule.\n")
    if not a.brief:
        lines += reading(flags)
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        json.dump(flags, open(os.path.splitext(a.out)[0] + ".flags.json", "w"), indent=1)


if __name__ == "__main__":
    main()
