"""The tables of council2.sh: the second council (gaps/council2.py) next to the first one, to the same agent without one and to the thinking
opponent. Reads the records of this job and, without writing them, those of the jobs before it. The options are those of
scripts/council_report.py (--set, --facts, --checks, --models, --first, --has, --try, --want), and

--first-council DIR   the checks of the first council (runs_council/checks): what became of the needed facts there, next to the second
--skip N              leave out the first N questions: with --first 1000 --skip 300 the questions nothing was made or changed on
--same URL MODEL      ask a model, for the facts for which the council put in another name than the true one, whether the two mean the same;
                      the answers are kept (same.jsonl) and only used in the tables. The council never sees them
--needed              only the table of the needed facts (a CPU, two minutes): also for the first council alone

An answer is right, "unknown" or wrong. The score is the right answers minus the wrong ones in % of the questions, so "unknown" costs nothing and
earns nothing (the truthfulness of the CRAG benchmark, Yang et al., NeurIPS 2024). 2WikiMultiHopQA is read on every type of question: the chain
questions of the jobs before (set 2wiki) and the others (set 2wiki_cmp: comparison, bridge_comparison) in the proportion they have in the benchmark.

What is read, fixed on 1 January 2027 after the first council had been run on the first 300 questions of each set, and before the second:
E1  2WikiMultiHopQA, every type, 40 % wrong: the score of 2d, which does not think, minus that of 2b with thinking, which is told the same words.
    From +3 points with both models: better
E2  PopQA and SimpleQuestions (one fact), 40 % wrong, the same difference, four cells: a mean from -2 and none under -10: not worse
E3  the KB as it is: the score of 2d minus that of 2b without thinking (the same words, no council), six cells: a mean from -2 and none under -6: no price
E1, E2 and E3 together: go, and questions nobody has looked at decide. Anything else: no go. One cell of 300 questions has an interval of about 9 points
to each side between two agents, and of 5 between the same agent with and without a council; that is why E2 and E3 go by the mean
Part of no go: the rule the first council was held to (C2, right answers only, against an opponent that has to answer), with 2d in its place;
2dg, which has to answer, against 2bg with thinking, which has to as well; the questions the model cannot answer alone; and
E4  2do, whose agent does not think and is shown only the KB's part (the council reads the passages), minus 2b, which thinks and sees both.
    The score, two worlds, six cells each: as good when the mean of the twelve is from -2 and none is under -10
Fixed on the evening of 1 January 2027, when the tables of Qwen3-14B without thinking were known (E1 and E3 had failed there, so E1 to E3 cannot say
go any more) and before any agent had thought over an entry the council had been at:
E5  does the council add anything to thinking? 2dn and 2b, both think and are told the same words (THINK=2d,2dn,2bx). 2dn, which corrects and fills no gap,
    because filling had cost both one-fact sets points. 40 % wrong: the mean of the six differences in the score from +3, its interval above 0, and none
    under -6; the KB as it is: the mean from -2 and none under -6; and 40 % wrong, against 2bx (it thinks, too, and is shown ten passages a find): the
    mean above 0 with its interval, or more text would do. All of it: it adds to thinking, and questions nobody has looked at decide. Otherwise it does not
Fixed on 2 January 2027, 00:47, before any result of E5, of 2bx without thinking or of Qwen3-32B over this council. From here on an agent is held only
against the same agent: neither thinks, or both do
E6  E5 word for word, and neither thinks. (Known by then: with Qwen3-14B 2dn is 17.8, 8.7 and 12.3 points above 2b with 40 % wrong, and 1.6, 2.7 and 2.0
    below it with the KB as it is.)
Fixed on 2 January 2027, 02:20, before any result on a question after the first 300 and on any of MuSiQue (unseen.sh)
      E5 and E6 are read again, word for word, on the questions 301 to 1,000 of the three sets. That decides; the first 300 were in view when the council was
      made. MuSiQue (552 questions, no one has looked at any) by itself: 2dn minus 2b, 40 % wrong: from +3 with both models; the KB as it is: none under -6
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import council_report as R  # noqa: E402
from gaps import council, council2  # noqa: E402
from gaps.io import append, read_jsonl, sample  # noqa: E402
from gaps.kg import KG, Wrong  # noqa: E402
from gaps.text import key  # noqa: E402
from onehop_report import read  # noqa: E402
from report import ci, table  # noqa: E402

P, W = "p00", "w40"
MINE, SCREEN, MUST = ("2d", False), ("2do", False), ("2dg", False)
SAME, THINKER = ("2b", False), ("2b", True)                 # told the same words as 2d, no council: without and with thinking
FORCED, WIDE, FIRST = ("2bg", True), ("2bx", True), ("2c", False)    # has to answer; is shown ten passages a find; the first council
OVER = ("2dn", True)                                         # E5: the council that corrects, under an agent that thinks
MORE_TEXT = ("2bx", False)                                  # E6: no thinking and no council, ten passages a find
CHAIN, OTHERS, EVERY = "2wiki", "2wiki_cmp", "2wiki_full"   # the chain questions, the other types, both together
MAIN = (EVERY, "popqa", "simpleq")
OTHERS_OF = 0.835                                           # other types for each chain question: 2,262 and 2,710 in the development half
R.TITLES.update({"musique": "MuSiQue, two facts", CHAIN: "2WikiMultiHopQA, chains", OTHERS: "2WikiMultiHopQA, the other types", EVERY: "2WikiMultiHopQA"})
R.NAMES.update({"2d": "THE SECOND COUNCIL (2d)", "2c": "the first council (2c)", "2dg": "2d that has to answer (2dg)",
                "2do": "2d, the agent sees only the KB's part (2do)", "2no": "the KB alone, no council (2no)", "2bx": "2b with ten passages a find (2bx)",
                "2dn": "2d that corrects and fills no gap (2dn)", "2df": "2d that only fills gaps (2df)", "2dh": "2d, the reader's first word (2dh)",
                "2d1": "2d without the second look (2d1)", "2dk": "2d, one worth for each witness (2dk)", "2dq": "2d that does not say when it is not certain (2dq)",
                "2dx": "2d that only takes out what is wrong (2dx)"})
PARTS = ("2dx", "2dn", "2do", "2df", "2dh", "2d1", "2dk", "2dq")
R.CELLS = (("2n", False), SAME, MORE_TEXT, THINKER, WIDE, ("2bg", False), FORCED, FIRST, ("2cg", True), MINE, ("2d", True), OVER, ("2dx", True), MUST, *((c, False) for c in PARTS), ("2no", False))
R.MINE = MINE
STATES = {P: ("there", "missing"), W: ("wrong", "missing", "beside", "right")}
SAYS = {"there": "every fact it needs is in the KB", "missing": "a fact it needs is not in the KB", "wrong": "the KB states another object for a fact it needs",
        "beside": "the right object and a wrong one", "right": "every fact it needs is in the KB and right"}
pct = R.pct
title = lambda q: R.TITLES.get(q.name, q.name)


def cut(name, n):
    """How many questions of a set go with n of the others."""
    return n if name != OTHERS else int(np.ceil(round(n * OTHERS_OF, 6)))


def joined(name, parts):
    """One set made of several, their questions one after the other."""
    q = object.__new__(R.Questions)
    q.name, q.hit, q.qids = name, None, [x for p in parts for x in p.qids]
    q.at = {x: i for i, x in enumerate(q.qids)}
    both = set.intersection(*(set(p.right) for p in parts))
    q.right = {k: np.concatenate([p.right[k] for p in parts]) for k in both}
    q.recs = {k: {x: r for p in parts for x, r in p.recs[k].items()} for k in both}
    q.data = {x: r for p in parts for x, r in p.data.items()}
    q.alone = {m: np.concatenate([p.alone[m] for p in parts]) for m in set.intersection(*(set(p.alone) for p in parts))}
    q.draws = np.random.default_rng(0).integers(0, len(q.qids), (R.B, len(q.qids)))
    return q


def alone(q, roots, m):
    """Is the answer right that the model gives without any source? None when it was not asked."""
    best = None
    for root in roots:
        d = os.path.join(root, P, m)
        yes = {r["qid"]: r["yes"] for r in read(os.path.join(d, "judge.jsonl")) if r["cond"] == "cb"}
        v = np.full(len(q.qids), np.nan)
        for r in read(os.path.join(d, "closed.jsonl")):
            if r["qid"] in q.at and (r["rule"] or r["unknown"] or r["qid"] in yes):
                v[q.at[r["qid"]]] = bool(r["rule"] or yes.get(r["qid"], False))
        if not np.isnan(v).all() and (best is None or np.isnan(v).sum() < np.isnan(best).sum()):
            best = v
    return best


def marks(q, m, w, c):
    """1 for a right answer, 0 for "unknown", -1 for a wrong one; nan where there is none or the judge has not read it."""
    v, recs = q.right[(m, w, *c)], q.recs[(m, w, *c)]
    unknown = np.array([x in recs and bool(recs[x]["unknown"]) for x in q.qids])
    return np.where(np.isnan(v), np.nan, np.where(v == 1, 1.0, np.where(unknown, 0.0, -1.0)))


def rates(v):
    """[right, unknown, wrong, the score] in %, of an array of marks."""
    v = v[~np.isnan(v)]
    return ["-"] * 4 if not len(v) else [f"{100 * np.mean(v == x):.1f}" for x in (1, 0, -1)] + [f"{100 * np.mean(v):+.1f}"]


def duel(q, m, w, a, b, only=None):
    """One agent against another on the questions both have: (the difference in the score with its interval, [score of a, score of b, more right
    answers, more wrong ones])."""
    x, y = marks(q, m, w, a), marks(q, m, w, b)
    ok = ~np.isnan(x) & ~np.isnan(y) & (True if only is None else only)
    d = np.where(ok, 100 * (x - y), np.nan)
    if not ok.any():
        return None
    more = lambda k: f"{100 * (np.mean(x[ok] == k) - np.mean(y[ok] == k)):+.1f}"
    return q.points(d), [f"{100 * np.mean(x[ok]):+.1f}", f"{100 * np.mean(y[ok]):+.1f}", more(1), more(-1)]


def mean_of(cells, a, b):
    """The mean difference in the score over cells (set, model, world), each as heavy as the other, with its interval: the questions of a set are drawn
    again together for both models and both worlds."""
    draws, points = [], []
    for q, m, w in cells:
        d = 100 * (marks(q, m, w, a) - marks(q, m, w, b))
        seen = ~np.isnan(d)
        points.append(d[seen].mean())
        draws.append(np.where(seen, d, 0)[q.draws].sum(1) / np.maximum(seen[q.draws].sum(1), 1))
    return float(np.mean(points)), *np.percentile(np.mean(draws, axis=0), [2.5, 97.5])


def three_ways(sets, models):
    rows = []
    for q in sets:
        for m in models:
            for c in R.CELLS:
                if q.there(m, c):
                    v = {w: marks(q, m, w, c) for w in (W, P)}
                    gave = v[W][~np.isnan(v[W]) & (v[W] != 0)]
                    rows.append([title(q), m, R.NAMES[c[0]], "on" if c[1] else "off", *rates(v[W]), f"{100 * np.mean(gave == 1):.1f}" if len(gave) else "-", *rates(v[P])])
    return [] if not rows else ["Right, unknown and wrong (% of the questions); the score is right minus wrong:", ""] + table(
        ["set", "model", "agent", "thinking", "40 % WRONG: right", "unknown", "wrong", "score", "right, of the answers it gave", "KB AS IT IS: right", "unknown", "wrong", "score"], rows)


def by_type(q, models):
    """Every type of question of 2WikiMultiHopQA by itself."""
    kind = np.array([q.data[x].get("group") or f"chain, {q.data[x]['type']}" for x in q.qids])
    rows = []
    for m in models:
        for c in (SAME, THINKER, MINE, OVER, ("2d", True)):
            if q.there(m, c):
                rows.append([m, R.NAMES[c[0]], "on" if c[1] else "off"] + [f"{rates(marks(q, m, W, c)[kind == k])[3]} / {rates(marks(q, m, P, c)[kind == k])[3]}" for k in sorted(set(kind))])
    return [] if not rows else [f"{title(q)}, the score by the type of the question: 40 % wrong / the KB as it is (questions):", ""] + table(
        ["model", "agent", "thinking", *(f"{k} ({int((kind == k).sum())})" for k in sorted(set(kind)))], rows)


def facts_file(path):
    return json.load(open(path, encoding="utf-8")) if path and os.path.exists(path) else None


def states(q, f):
    """{world: what the KB holds of the facts of each question}, None without the file of facts."""
    if f is None or any(x not in f["has"] for x in q.qids):
        return None
    if "levels" in f:
        i, j = f["levels"].index(0), f["levels"].index(40)
        now = lambda x: f["has"][x][j]
        gone = lambda x: "0" in f["has"][x][i]
    else:
        now, gone = lambda x: (f["has"][x] or {}).get("w40", ""), lambda x: not (f["has"][x] or {}).get("w40")      # "": the KB as it is does not have it either
    w = ["wrong" if "x" in now(x) else "missing" if gone(x) else "beside" if "b" in now(x) else "right" for x in q.qids]
    return {P: np.array(["missing" if gone(x) else "there" for x in q.qids]), W: np.array(w)}


def by_state(q, models, st):
    if st is None:
        return []
    L = ["Right answers (%) by what the KB holds of the facts a question needs (questions):", ""]
    for w, what in ((P, "The KB as it is"), (W, "40 % wrong")):
        rows = []
        for m in models:
            for c in R.CELLS:
                if q.there(m, c):
                    v = q.right[(m, w, *c)]
                    rows.append([m, R.NAMES[c[0]], "on" if c[1] else "off", pct(v)] + [pct(v[st[w] == s]) for s in STATES[w]])
        if rows:
            L += [f"{what}:", ""] + table(["model", "agent", "thinking", "all"] + [f"{SAYS[s]} ({int((st[w] == s).sum())})" for s in STATES[w]], rows)
    return L


def on_off(qs, models):
    """The council under an agent next to the same agent without one: neither thinks, or both do."""
    L = []
    for text, value, sign in (("right answers (%)", lambda q, m, w, c: q.right[(m, w, *c)], ""), ("the score, right minus wrong", marks, "+")):
        rows = []
        for q in qs:
            for m in models:
                for x in (False, True):
                    if not q.there(m, ("2b", x)) or not any(q.there(m, (c, x)) for c in ("2dn", "2dx")):
                        continue
                    line = [title(q), m, "on" if x else "off"]
                    for w in (W, P):
                        plain = value(q, m, w, ("2b", x))
                        line.append(f"{100 * np.nanmean(plain):{sign}.1f}")
                        for c in ("2dn", "2dx", "2bx")[:3 if w == W else 2]:
                            if q.there(m, (c, x)):
                                v = value(q, m, w, (c, x))
                                line += [f"{100 * np.nanmean(v):{sign}.1f}", ci(q.points(100 * (v - plain)))]
                            else:
                                line += ["-", "-"]
                    rows.append(line)
        if rows:
            L += [f"The same agent with and without the council: neither thinks (off), or both do (on); {text}:", ""] + table(
                ["set", "model", "thinking", "40 % WRONG: no council (2b)", "it corrects (2dn)", "minus 2b", "it only takes out (2dx)", "minus 2b", "no council, ten passages a find (2bx)", "minus 2b",
                 "KB AS IT IS: no council (2b)", "it corrects (2dn)", "minus 2b", "it only takes out (2dx)", "minus 2b"], rows)
    return L


def readings(qs, models, chain, what="the first questions"):
    """E1 to E4, and what is printed beside them. qs: the sets that are read; chain: the chain questions, for the first council's rule."""
    have = lambda a, b: [(q, m) for q in qs for m in models if q.there(m, a) and q.there(m, b)]
    L, at = on_off(qs, models), {}
    for k, a, b, text in (("thinker", MINE, THINKER, "The second council without thinking (2d) minus the agent that thinks (2b); both may say \"unknown\":"),
                          ("plain", MINE, SAME, "The second council minus the same agent, told the same words, without a council (2b), no thinking:"),
                          ("wide", MINE, WIDE, "The second council minus the thinking agent that is shown ten passages a find, about as much text as the council reads (2bx):"),
                          ("screen", SCREEN, THINKER, "An agent that does not think and sees only the KB's part, the council under it (2do), minus the one that thinks and sees both (2b):"),
                          ("over", OVER, THINKER, "Both think: over the council that corrects and fills no gap (2dn) minus without a council (2b):"),
                          ("over text", OVER, WIDE, "Both think: over that council (2dn) minus without one and shown ten passages a find (2bx):"),
                          ("over 2d", ("2d", True), THINKER, "Both think: over the whole council (2d) minus without a council (2b):"),
                          ("under", ("2dn", False), SAME, "Neither thinks: over the council that corrects and fills no gap (2dn) minus without a council (2b):"),
                          ("under text", ("2dn", False), MORE_TEXT, "Neither thinks: over that council (2dn) minus without one and shown ten passages a find (2bx):")):
        rows = []
        for q, m in have(a, b):
            d = {w: duel(q, m, w, a, b) for w in (W, P)}
            at[k, q.name, m] = {w: d[w][0][0] for w in d}
            rows.append([title(q), m, *(x for w in (W, P) for x in (*d[w][1][:2], ci(d[w][0]), *d[w][1][2:]))])
        if rows:
            one, two = a[0], b[0]
            L += [text, ""] + table(["set", "model", f"40 % WRONG: score of {one}", f"of {two}", "difference", "more right", "more wrong",
                                     f"KB AS IT IS: score of {one}", f"of {two}", "difference", "more right", "more wrong"], rows)
    if not at:
        return []
    cells = lambda a, b, worlds, names: [(q, m, w) for w in worlds for q, m in have(a, b) if q.name in names]
    of = lambda k, group: [at[k, q.name, m][w] for q, m, w in group]
    c1, c2, c3 = cells(MINE, THINKER, (W,), (EVERY,)), cells(MINE, THINKER, (W,), ("popqa", "simpleq")), cells(MINE, SAME, (P,), MAIN)
    two, one, price = of("thinker", c1), of("thinker", c2), of("plain", c3)
    full = len(two) == 2 and len(one) == 4 and len(price) == 6
    from_mean = lambda v, low: bool(v) and np.mean(v) >= -2 and min(v) >= low
    e1, e2, e3 = bool(two) and min(two) >= 3, from_mean(one, -10), from_mean(price, -6)
    show = lambda v: ", ".join(f"{x:+.1f}" for x in v) or "-"
    mean = lambda group, a, b: f"mean {ci(mean_of(group, a, b))}" if group else "-"
    word = lambda v, n, yes, good, bad: (good if yes else bad) if len(v) == n else f"open, {len(v)} of {n} cells so far"
    L += [f"The readings on {what} (the score: right minus wrong, \"unknown\" counts 0):", ""]
    if two or one or price:                                        # unseen.sh does not run 2d
        L += [f"E1  2WikiMultiHopQA, every type of question, 40 % wrong, against the thinking agent: {show(two)}; {mean(c1, MINE, THINKER)} -> {word(two, 2, e1, 'better', 'not better')} (from +3 with both models)",
              f"E2  one fact, 40 % wrong, against the thinking agent: {show(one)}; {mean(c2, MINE, THINKER)} -> {word(one, 4, e2, 'not worse', 'worse')} (a mean from -2, none under -10)",
              f"E3  the KB as it is, against the same agent without a council: {show(price)}; {mean(c3, MINE, SAME)} -> {word(price, 6, e3, 'no price', 'a price')} (a mean from -2, none under -6)",
              f"-> {'GO' if e1 and e2 and e3 else 'NO GO'}" if full else "-> open", ""]
    c5, c6 = cells(MINE, THINKER, (W,), ("musique",)), cells(MINE, SAME, (P,), ("musique",))
    if c5:
        v = of("thinker", c5)
        L += [f"MuSiQue, questions nobody has looked at, read as E1 and E3 are: 40 % wrong, against the thinking agent {show(v)}; {mean(c5, MINE, THINKER)} -> "
              f"{word(v, 2, min(v) >= 3, 'better here, too', 'not better here')}; the KB as it is, against the same agent without a council {show(of('plain', c6))}", ""]
    c4 = cells(SCREEN, THINKER, (W, P), MAIN)
    screen = of("screen", c4)
    if screen:
        L += [f"E4  (part of no go) the KB's part alone, without thinking, against thinking and seeing both: {len(screen)} cells, {mean(c4, SCREEN, THINKER)}, the lowest {min(screen):+.1f} -> "
              + word(screen, 12, from_mean(screen, -10), "as good", "not as good") + " (a mean from -2, none under -10)", ""]
    for tag, over, plain, wide, k, kw, text in (("E5", OVER, THINKER, WIDE, "over", "over text", "both think"), ("E6", ("2dn", False), SAME, MORE_TEXT, "under", "under text", "neither thinks")):
        c7, c8, c9 = cells(over, plain, (W,), MAIN), cells(over, plain, (P,), MAIN), cells(over, wide, (W,), MAIN)
        c10, c11 = cells(over, plain, (W,), ("musique",)), cells(over, plain, (P,), ("musique",))
        new = [] if not c10 else [f"{tag} on MuSiQue, which nobody has looked at ({text}; 2dn minus 2b): 40 % wrong {show(of(k, c10))}; {mean(c10, over, plain)} (from +3 with both models)   |   "
                                  f"the KB as it is {show(of(k, c11))} (none under -6) -> " + word(of(k, c10), 2, min(of(k, c10)) >= 3 and min(of(k, c11)) >= -6, "here, too", "not here"), ""]
        if not c7:
            L += new
            continue
        x, y, m7, m9 = of(k, c7), of(k, c8), mean_of(c7, over, plain), mean_of(c9, over, wide) if c9 else None
        yes = m7[0] >= 3 and m7[1] > 0 and min(x) >= -6 and np.mean(y) >= -2 and min(y) >= -6 and m9 is not None and m9[1] > 0
        done = len(x) == 6 and len(c9) == 6
        L += [f"{tag}  does the council raise the same agent ({text}; 2dn minus 2b): 40 % wrong {show(x)}; mean {ci(m7)} (from +3, above 0, none under -6)   |   the KB as it is {show(y)}; "
              f"{mean(c8, over, plain)} (from -2, none under -6)   |   40 % wrong, against ten passages a find (2bx) {show(of(kw, c9))}; {mean(c9, over, wide)} (above 0) -> "
              + (("it does" if yes else "it does not") if done else f"open, {len(x)} of 6 cells so far, {len(c9)} of 6 against 2bx"), "", *new]
    fix, cut = ("2dn", False), ("2dx", False)                         # E7: fixed for the questions after the first 300, printed for the first, too
    c12, c13 = cells(fix, cut, (W,), MAIN), cells(fix, cut, (P,), MAIN)
    if c12:
        each = lambda group: show([duel(q, m, w, fix, cut)[0][0] for q, m, w in group])
        m12, m13 = mean_of(c12, fix, cut), mean_of(c13, fix, cut)
        tell = "to correct is better" if m12[1] > 0 else "to delete is better" if m12[2] < 0 else "as good as each other" if m12[1] >= -3 and m12[2] <= 3 else "cannot be told"
        cheap = "to correct costs more" if m13[2] < 0 else "to delete costs more" if m13[1] > 0 else "no difference to be seen"
        L += [f"E7  to correct or only to delete (neither thinks; 2dn minus 2dx): 40 % wrong {each(c12)}; mean {ci(m12)} (the same: both ends within 3) -> {word(c12, 6, True, tell, '')}   |   "
              f"the KB as it is {each(c13)}; mean {ci(m13)} -> {word(c13, 6, True, cheap, '')}", ""]
    # right answers only: both have to answer; and the rule of the first council
    rows, means = [], []
    for q, m in have(MUST, FORCED):
        d = {w: q.diff(m, w, MUST, FORCED) for w in (W, P)}
        means.append([d[W][0], d[P][0]])
        rows.append([title(q), m, *q.side_by_side(m, W, MUST, FORCED), ci(d[W]), *q.side_by_side(m, P, MUST, FORCED), ci(d[P])])
    if rows:
        L += ["Both have to answer, right answers alone (%): the council without thinking (2dg) minus the agent that thinks (2bg); part of no go:", ""] + table(
            ["set", "model", "40 % WRONG: 2dg", "2bg", "difference", "KB AS IT IS: 2dg", "2bg", "difference"], rows) + [
            f"mean of the {len(rows)} cells: {np.mean(means, axis=0)[0]:+.1f} with 40 % wrong, {np.mean(means, axis=0)[1]:+.1f} with the KB as it is", ""]
    old = [(q.diff(m, W, MINE, FORCED)[0], q.diff(m, P, MINE, FORCED)[0]) for q in [*chain, *(x for x in qs if x.name in ("popqa", "simpleq"))] for m in models if q.there(m, MINE) and q.there(m, FORCED)]
    if old:
        good, bad, fine = sum(x >= 3 for x, _ in old), sum(x <= -3 for x, _ in old), sum(x >= -2 for _, x in old)
        L += [f"The rule the first council was held to (C2; part of no go), with 2d in its place. Right answers alone, the chain questions, and only the opponent has to answer: 40 % wrong "
              f"{show([x for x, _ in old])}: {good} of {len(old)} at +3 or above and {bad} at -3 or below; the KB as it is, {fine} at -2 or above -> "
              + (("GO" if good >= 4 and not bad and fine >= 4 else "STOP") if len(old) == 6 else "open"), ""]
    return L


def won_back(qs, models):
    """What wrong facts cost the agent that is shown both, how much of it each remedy wins back, and what the remedy costs when nothing is wrong."""
    remedies = ((THINKER, "the agent thinks (2b)"), (("2dx", False), "wrong objects are only taken out (2dx)"), (("2dn", False), "they are corrected (2dn)"),
                (MINE, "corrected, and gaps filled (2d)"), (OVER, "2dn, and the agent thinks"), (("2d", True), "2d, and the agent thinks"))
    tables = []
    for text, value in (("by the score (right minus wrong)", marks), ("by right answers alone", lambda q, m, w, c: q.right[(m, w, *c)])):
        rows = []
        for q in qs:
            for m in models:
                if not q.there(m, SAME):
                    continue
                good, bad = value(q, m, P, SAME), value(q, m, W, SAME)
                line = []
                for c, _ in remedies:
                    if not q.there(m, c):
                        line += ["-", "-"]
                        continue
                    x, price = value(q, m, W, c), value(q, m, P, c) - good
                    ok = ~np.isnan(good) & ~np.isnan(bad) & ~np.isnan(x)
                    won, lost = np.where(ok, x - bad, 0), np.where(ok, good - bad, 0)
                    if lost.sum() <= 0:
                        line += ["-", "-"]
                        continue
                    draws = won[q.draws].sum(1) / np.maximum(lost[q.draws].sum(1), 1)
                    low, high = np.percentile(draws, [2.5, 97.5])
                    line += [f"{100 * won.sum() / lost.sum():.0f} [{100 * low:.0f}, {100 * high:.0f}]", f"{100 * np.nanmean(price):+.1f}"]
                if any(x != "-" for x in line):
                    rows.append([title(q), m, f"{100 * np.nanmean(good):.1f}", f"{100 * np.nanmean(bad):.1f}", *line])
        if rows:
            shown = [i for i, _ in enumerate(remedies) if any(r[4 + 2 * i] != "-" for r in rows)]
            keep = [0, 1, 2, 3, *(j for i in shown for j in (4 + 2 * i, 5 + 2 * i))]
            head = ["set", "model", "2b, the KB as it is", "2b, 40 % WRONG", *(x for _, name in remedies for x in (f"won back, %: {name}", "its price with the KB as it is"))]
            tables += [f"What the wrong facts cost the agent that is shown both (2b, no thinking), and how much of that each remedy wins back, {text}:", ""] + table(
                [head[j] for j in keep], [[r[j] for j in keep] for r in rows])
    return tables


def not_by_heart(qs, models):
    """Does it only win where the model knows the answer anyway? The questions the model gets wrong when it has no source at all."""
    rows = []
    for q in qs:
        for m in models:
            if m not in q.alone or not q.there(m, MINE) or not q.there(m, THINKER) or not q.there(m, SAME):
                continue
            hard = q.alone[m] == 0
            x, y = duel(q, m, W, MINE, THINKER, hard), duel(q, m, W, MINE, SAME, hard)
            if x and y:
                rows.append([title(q), m, pct(q.alone[m]), str(int(hard.sum())), x[1][0], x[1][1], ci(x[0]), y[1][1], ci(y[0])])
    return [] if not rows else ["Only the questions the model gets wrong when it is asked without any source (40 % wrong, the score):", ""] + table(
        ["set", "model", "the model alone is right (%)", "questions it gets wrong", "2d", "2b, thinking", "difference", "2b, no thinking", "difference"], rows)


def episodes(q, roots, m, w, c):
    """The records of one agent on these questions, and the tokens of its turns when it thinks: from the folder that has most of them."""
    best, tokens = [], []
    for root in roots[q.name]:
        d = os.path.join(root, w, m)
        cfg = facts_file(os.path.join(d, "run.json"))
        if cfg and ("+think" in cfg["prompts"]) == c[1]:
            eps = [r for r in read(os.path.join(d, "episodes.jsonl")) if r["cond"] == c[0] and r["qid"] in q.at]
            if len(eps) > len(best):
                best, tokens = eps, [x["tokens"] or 0 for x in read(os.path.join(d, "think.jsonl"))] if c[1] else []
    return best, tokens


def screens(sets, roots, models):
    """What the agent is shown and what it writes, a question; and the scores without the judge."""
    rows, strict = [], []
    for q in sets:
        for m in models:
            for c in (SAME, MORE_TEXT, THINKER, FORCED, WIDE, MINE, MUST, SCREEN, OVER, ("2d", True)):
                if not q.there(m, c):
                    continue
                got = {w: episodes(q, roots, m, w, c) for w in (P, W)}
                eps, t = got[W]
                name = [R.TITLES.get(q.name, q.name), m, R.NAMES[c[0]], "on" if c[1] else "off"]
                size = lambda role: f"{np.mean([sum(len(x['content']) for x in r['messages'][2:] if x['role'] == role) for r in eps]):,.0f}"
                rows.append([*name, size("user"), size("assistant"), f"{np.mean(t) * np.mean([r['turns'] for r in eps]):,.0f}" if t else "-"])
                strict.append([*name] + [f"{100 * np.mean([bool(r['rule']) for r in got[w][0]]):.1f}" for w in (P, W)])
    if not rows:
        return []
    return ["Without the judge: only answers that equal the reference or one of its other names count as right (%):", ""] + table(
        ["set", "model", "agent", "thinking", "KB as it is", "40 % wrong"], strict) + [
        "What the agent itself is shown and writes, a question (40 % wrong; the witnesses' cost is in the table below):", ""] + table(
        ["set", "model", "agent", "thinking", "characters it is shown", "characters it writes, without thoughts", "tokens it writes, thoughts included"], rows)


def parts(qs, models):
    rows = []
    for q in qs:
        for m in models:
            pairs = [("2d minus " + R.NAMES[c], MINE, (c, False)) for c in PARTS] + [(f"both think: {c} minus 2b", (c, True), THINKER) for c in ("2dn", "2dx", "2d")]
            for text, x, y in pairs:
                if q.there(m, x) and q.there(m, y):
                    d = {w: duel(q, m, w, x, y) for w in (W, P)}
                    rows.append([title(q), m, text, *(v for w in (W, P) for v in (ci(d[w][0]), *d[w][1][2:]))])
    return [] if not rows else ["What each part is for (the score, and how many more right and more wrong answers; part of no reading):", ""] + table(
        ["set", "model", "", "40 % WRONG", "more right", "more wrong", "KB AS IT IS", "more right", "more wrong"], rows)


class Facts:
    """What the councils made of the KB's facts, held against the KB as it is. Only the report knows which are wrong."""

    def __init__(self, root, first, kg, seed):
        self.root, self.first, self.path, self.seed, self.kgs, self.kept = root, first, kg, seed, {}, {}

    def world(self, w):
        if P not in self.kgs:
            self.kgs[P] = KG(self.path)
        if w not in self.kgs:
            self.kgs[w] = Wrong(self.kgs[P], 0.4, self.seed)
        return self.kgs[w]

    def folder(self, which, corpus, w, m):
        """{(row, relation): (record, outcome, the names that are shown)}, the worth of the witnesses, for the first or the second council."""
        at = which, corpus, w, m
        if at not in self.kept:
            d = os.path.join(self.root if which == 2 else self.first or "-", corpus, w, m)
            test = facts_file(os.path.join(d, "trust.json"))
            out = {}
            if test:
                way = council2.STANDARD
                for r in read(os.path.join(d, "checks.jsonl")):
                    if which == 1:
                        did = council.verdict(r, test["trust"])[0]
                    else:
                        did = council2.settle(r, council2.worth(test["held"], r, way, test["edges"]), way)[0]
                    out[r["row"], r["relation"]] = r, did
            same = {(r["row"], r["relation"]): r["same"] for r in read(os.path.join(d, "same.jsonl"))} if which == 2 else {}
            self.kept[at] = out, test, same, d
        return self.kept[at]

    def named(self, r, good):
        """Is what the passages say the true object, by its names?"""
        true = self.world(P)
        return any(council.alike(true.title(o), v) or o in true.named("n", key(v)) or council.alike(true.title(o), s) for o in good for v, s in zip(r["said"], r["shows"])) \
            or (bool(r["back"]) and any(council.alike(true.title(o), s) for o in good for s in r["shows"]))

    def end(self, r, did, good, now, same):
        """How a fact ends: the KB's objects as they are, the passages' object that is the true one, or another."""
        if did in ("kept", "left", "hidden", "trimmed"):
            return {"kept": "as it is", "left": "as it is", "hidden": "hidden", "trimmed": "some taken out"}[did]
        fits = self.named(r, good) or same.get((r["row"], r["relation"]), False)
        if did == "open":                                        # is the true object among those that are shown?
            there = any(o in good for o in now.objects(r["row"], r["relation"])) or (fits and bool(council2.stands(r, council2.STANDARD)[0]) and r["ruling"] != "k")
            return "said to be not certain, the true object " + ("among those shown" if there else "not there")
        return ("the true object" if fits else "another object") + (" beside the KB's" if did == "both" else "")

    def ask_same(self, url, model, models, at=None):
        """Another name than the true one, or another thing? For the tables only. models: whose councils ("x": all there are); at: which
        corpora and worlds ("own/w40"), all when none is given: another job of the same model may be at work in the others."""
        helper = None
        for corpus in ("own", "wiki18"):
            for w in (W, P):
                if at and f"{corpus}/{w}" not in at:
                    continue
                for m in sorted(os.listdir(os.path.join(self.root, corpus, w))) if os.path.isdir(os.path.join(self.root, corpus, w)) else []:
                    if m not in models and models != ["x"]:                  # another job may be at work there
                        continue
                    out, test, same, d = self.folder(2, corpus, w, m)
                    todo = []
                    for (row, rel), (r, did) in out.items():
                        good = self.world(P).objects(row, rel)
                        if did in ("replaced", "both", "open") and r["said"] and good and (row, rel) not in same and not self.named(r, good):
                            todo.append((r, good))
                    if not todo:
                        continue
                    helper = helper or council.Helper(model, url)
                    from concurrent.futures import ThreadPoolExecutor
                    true = self.world(P)
                    ask = lambda x: helper.ask(council.SAME.format(title=x[0]["title"], relation=x[0]["relation"], a="; ".join(true.title(o) for o in x[1][:8]),
                                                                  b="; ".join(x[0]["said"])), 4).lower().startswith("yes")
                    with ThreadPoolExecutor(16) as ex:
                        for (r, _), yes in zip(todo, ex.map(ask, todo)):
                            append(os.path.join(d, "same.jsonl"), {"row": r["row"], "relation": r["relation"], "same": yes})
                    print(f"[council2] {corpus}, {w}, {m}: {len(todo)} names held against the true ones")

    # ---- the facts the questions need
    def needed(self, sets, files, models):
        """Where the KB states another object for a fact a question needs: what the council made of that fact."""
        rows, shown = [], {1: {}, 2: {}}
        for q in sets:
            f = files.get(q.name)
            if f is None:
                continue
            corpus = "own" if q.name == "2wiki" else "wiki18"
            st = states(q, f)
            for m in models:
                for which, cell in ((1, FIRST), (2, MINE)):
                    out, test, same, _ = self.folder(which, corpus, W, m)
                    if not test or not q.there(m, cell):
                        continue
                    n, right, v = Counter(), Counter(), q.right[(m, W, *cell)]
                    true, now = self.world(P), self.world(W)
                    for i, x in enumerate(q.qids):
                        if st[W][i] != "wrong" or np.isnan(v[i]):
                            continue
                        ends = []
                        for row, rel in self.facts_of(q.name, q.data[x], f["has"][x], true):
                            good = set(true.objects(row, rel))
                            if all(o in good for o in now.objects(row, rel)):
                                continue                                 # this one is not wrong
                            if (row, rel) not in out:
                                ends.append("never asked for")
                                continue
                            r, did = out[row, rel]
                            e = self.end(r, did, good, now, same)
                            if e in ("as it is", "hidden", "some taken out"):
                                if not r["said"]:
                                    e += ": the passages silent"
                                elif which == 2 and (r["ruling"] == "k" or (r["ruling"] == "none" and not r["tm"])):
                                    e += ": the reader took its word back"
                                elif r["kt"]:
                                    e += ": the reader agreed with the KB"
                                else:
                                    e += ": weighed"
                            ends.append(e)
                            if not e.startswith("the true") and len(shown[which].setdefault((m, e), [])) < 3:
                                said = r["replies"]["T"] if which == 1 else f"(look {r['look']}) {r['replies']['T'][-1]}"
                                shown[which][m, e].append(f"{r['title']} | {rel}: KB {'; '.join(r['kb_titles'][:3])}. True {'; '.join(true.title(o) for o in list(good)[:3])}. "
                                                          f"Reader: {said[:90]!r}. Model {'; '.join(r['known']) or '-'}" + (f". Both heard: {r['ruling']}" if which == 2 and r["ruling"] else ""))
                        if not ends:
                            continue
                        worst = max(ends, key=lambda e: ("the true" not in e, e))
                        n[worst] += 1
                        right[worst] += v[i]
                    total = sum(n.values())
                    for e, k in n.most_common():
                        rows.append([R.TITLES.get(q.name, q.name), m, "first" if which == 1 else "second", e, str(k), f"{100 * k / total:.1f}", f"{100 * right[e] / k:.1f}"])
        L = [] if not rows else ["The questions for which the KB states another object for a needed fact (40 % wrong): what the council made of that fact (of two wrong ones the worse), "
                                 "and how many of them were answered rightly:", ""] + table(["set", "model", "council", "the needed fact", "questions", "%", "answered rightly (%)"], rows)
        which = 2 if shown[2] else 1
        if shown[which]:
            L += [f"Needed facts that did not come right, the {'second' if which == 2 else 'first'} council (statements made wrong for the test, not facts):", ""] + \
                 [f"- {m}, {k}: {x}" for (m, k), xs in shown[which].items() for x in xs] + [""]
        return L

    @staticmethod
    def facts_of(name, q, has, kg):
        """(row, relation) of each fact of a question that the KB has as it is."""
        if "s" in q:
            return [(kg.row(q["s"]["id"]), q["relation"])] if has and q["relation"] in kg.rel_code else []
        ids, out = (q["x"]["id"], q["d"]["id"]), []
        for i, (x, rel) in enumerate(zip(ids, q["relations"])):
            if rel in kg.rel_code and x and kg.row(x) >= 0 and kg.objects(kg.row(x), rel):
                out.append((kg.row(x), rel))
        return out

    def gaps_filled(self, sets, files, models):
        """Questions that need something the KB does not have: was it put there?"""
        rows = []
        for q in sets:
            f = files.get(q.name)
            st = states(q, f) if f else None
            for m in models:
                for w in (P, W):
                    r = q.recs.get((m, w, *MINE))
                    if st is None or not r:
                        continue
                    n = Counter()
                    for i, x in enumerate(q.qids):
                        if st[P][i] != "missing" or x not in r:
                            continue
                        put = [v for e in r[x]["council"] or [] for v in e.get("filled") or []]
                        want = self.missing_names(q.name, q.data[x], f["has"][x])
                        n["right" if any(council.alike(v, a) for v in put for a in want) else "other" if put else "nothing"] += 1
                        n["all"] += 1
                    if n["all"]:
                        rows.append([R.TITLES.get(q.name, q.name), m, "as it is" if w == P else "40 % wrong", str(n["all"])] +
                                    [f"{100 * n[k] / n['all']:.1f}" for k in ("right", "other", "nothing")])
        return [] if not rows else ["The questions that need a fact the KB does not have: what was put into the gaps of the entries they opened (%; by the names, so a right object "
                                    "in other words counts as another):", ""] + table(["set", "model", "KB", "questions", "the missing object among them", "only others", "nothing"], rows)

    @staticmethod
    def missing_names(name, q, has):
        if "s" in q:
            return [*q["golds"], q["o"]["label"]]
        out = []
        for c, x in zip(has[0], (("d",), ("y",))):
            if c == "0":
                out += [q[x[0]].get("title") or "", q[x[0]]["label"]] + (q["golds"] if x[0] == "y" else [])
        return [x for x in out if x]

    # ---- every fact the agents asked for
    def all_facts(self, models):
        worth, ends, heard, looks, fooled, twins = [], [], [], [], [], []
        true = None
        for corpus in ("own", "wiki18"):
            for w in (W, P):
                for m in models:
                    out, test, same, _ = self.folder(2, corpus, w, m)
                    if not test:
                        continue
                    true, now = self.world(P), self.world(w)
                    n, h, k, sound, pair = Counter(), Counter(), Counter(), [], Counter()
                    for (row, rel), (r, did) in out.items():
                        good = set(true.objects(row, rel))
                        bad = any(o not in good for o in now.objects(row, rel))
                        if r.get("audit"):
                            sound.append(not bad)
                            if bad and r["tm"] and (r["kt"] or r["km"]) and len(fooled) < 10 and w == W:
                                fooled.append(f"- {m}: {r['title']} | {rel}: KB {'; '.join(r['kb_titles'][:3])}. True {'; '.join(true.title(o) for o in list(good)[:3])}. "
                                              f"Passages {'; '.join(r['said'])}. Model {'; '.join(r['known'])}")
                        else:
                            n[bad, self.end(r, did, good, now, same)] += 1
                        if r["replies"]["H"]:
                            h[bad, r["ruling"]] += 1
                        k[bad, r["look"] if r["said"] else 0] += 1
                        if r["said"] and now.objects(row, rel) and not any(o in good for o in now.objects(row, rel)) and self.named(r, good):
                            pair[bool(r["kt"])] += 1
                    where = [{"own": "2WikiMultiHopQA", "wiki18": "PopQA, SimpleQuestions"}[corpus], "40 % wrong" if w == W else "as it is", m]
                    t, c = test["trust"], test["keys"]
                    worth.append(where + [f"{t['K']:.2f} ({c['K']})", f"{np.mean(sound):.2f}" if sound else "-", f"{t['T']:.2f} ({c['T']})", f"{t['M']:.2f} ({c['M']})"])
                    if pair:
                        twins.append(where + [f"{sum(pair.values()):,}", f"{100 * pair[True] / sum(pair.values()):.1f}"])
                    for b in (True, False):
                        total = sum(v for (x, _), v in n.items() if x == b)
                        if total:
                            s = lambda *keys: f"{100 * sum(n[b, x] for x in keys) / total:.1f}"
                            unsure = "said to be not certain, the true object "
                            ends.append(where + ["wrong" if b else "right", f"{total:,}", s("as it is"), s("some taken out"), s("the true object"), s("the true object beside the KB's"),
                                                 s("another object"), s("another object beside the KB's"), s(unsure + "among those shown"), s(unsure + "not there")])
                        total = sum(v for (x, _), v in h.items() if x == b)
                        if total:
                            heard.append(where + ["wrong" if b else "right", str(total)] + [f"{100 * h[b, x] / total:.1f}" for x in ("t", "k", "both", "none", None)])
                        total = sum(v for (x, _), v in k.items() if x == b)
                        if total:
                            looks.append(where + ["wrong" if b else "right", str(total)] + [f"{100 * k[b, x] / total:.1f}" for x in (1, 2, 0)])
        L = []
        if worth:
            L += ["What each witness is worth, found out without an answer key (in brackets: the keys):", ""] + table(
                ["", "KB", "model", "the KB, by the audit", "the KB, in truth (never shown to the council)", "the passages, by the audit", "the model itself, by the audit"], worth)
            L += ["The KB's facts the agents asked for, and how they were shown (% of the right ones, of the wrong ones):", ""] + table(
                ["", "KB", "model", "the KB's objects are", "facts", "as they are", "some taken out", "the true object", "the true object beside the KB's", "another object", "another beside the KB's",
                 "said to be not certain: the true object is there", "it is not there"], ends)
            L += ["Where the passages named another object, both sides were heard (audit and questions together): the reader ... (%)", ""] + table(
                ["", "KB", "model", "the KB's objects are", "facts", "stood by its word", "went over to the KB's", "said both", "said neither", "gave no clear reply"], heard)
            L += ["The reader found an object (audit and questions together, %)", ""] + table(
                ["", "KB", "model", "the KB's objects are", "facts", "in the first look", "in the second", "in neither"], looks)
        if twins:
            L += ["The KB has only wrong objects and the reader named the true one (audit and questions together): how often the model took the two for the same, so that the KB's stayed", ""] + table(
                ["", "KB", "model", "facts", "taken for the same (%)"], twins)
        if fooled:
            L += ["Facts of the audit that are wrong in the KB and passed for right there, because a witness agreed with the KB:", "", *fooled, ""]
        return L


def fills(sets, models):
    rows = []
    for q in sets:
        for m in models:
            for w in (P, W):
                n = Counter()
                for r in q.recs.get((m, w, *MINE), {}).values():
                    for e in r["council"] or []:
                        n["all"] += 1
                        n["open"] += e.get("filled") is not None
                        n["filled"] += bool(e.get("filled"))
                        n["unknown"] += not e.get("known", True)
                        n["unknown filled"] += not e.get("known", True) and bool(e.get("filled"))
                if n["all"]:
                    rows.append([R.TITLES.get(q.name, q.name), m, "as it is" if w == P else "40 % wrong", f"{n['all']:,}", f"{100 * n['open'] / n['all']:.1f}",
                                 f"{100 * n['filled'] / n['all']:.1f}", f"{100 * n['unknown'] / n['all']:.1f}", f"{100 * n['unknown filled'] / n['all']:.1f}"])
    return [] if not rows else ["Gaps (of the entries the agents asked for, %):", ""] + table(
        ["set", "model", "KB", "entries", "the KB does not give what was asked for", "... and an object was put in", "entities the KB does not know", "... and an object was put in"], rows)


def cost(mine, sets, models):
    rows, tests = [], []
    for q in sets:
        for m in models:
            for x in ("off", "on"):
                n, used, turns, tokens = 0, np.zeros(3), [], []
                for w in (P, W):
                    d = os.path.join(mine, x, q.name, w, m)
                    for r in read(os.path.join(d, "council_cost.jsonl")):
                        if MINE[0] in r["conds"].split(","):
                            used += np.array([r["calls"], r["read"], r["wrote"]]) - np.array(r["audit"])
                            tests += [r["audit"]] if r["audit"][0] else []
                    eps = [r for r in read(os.path.join(d, "episodes.jsonl")) if r["cond"] == MINE[0]]
                    n, turns = n + len(eps), turns + [r["turns"] for r in eps]
                    tokens += [t["tokens"] or 0 for t in read(os.path.join(d, "think.jsonl"))]
                if n:
                    rows.append([R.TITLES.get(q.name, q.name), m, x, str(n), f"{used[0] / n:.1f}", f"{used[1] / n:,.0f}", f"{used[2] / n:,.0f}",
                                 f"{np.mean(tokens) * np.mean(turns):,.0f}" if tokens else "-"])
    L = [] if not rows else ["What the witnesses cost, both worlds together (a fact is asked about once; several conditions of one run share the bill):", ""] + table(
        ["set", "model", "thinking", "episodes", "short questions an episode", "tokens they read", "tokens they write", "tokens the agent writes, its thoughts included"], rows)
    if tests:
        L += ["The audit, once for a model, a world and a corpus: {:,.0f} short questions, {:,.0f} tokens read, {:,.0f} written (mean of {}).".format(*np.mean(tests, axis=0), len(tests)), ""]
    return L


def asked(sets, a):
    """After a small try: was the council asked at all?"""
    bad = 0
    for q in sets:
        for c, think in (x.split(":") for x in a.want if x.startswith("2d")):
            for m in a.models:
                for w in a.worlds or (P, W):
                    if not any(r["council"] for r in q.recs.get((m, w, c, think == "on"), {}).values()):
                        print(f"[council] try, {q.name}, {w}, {c}, thinking {think}: the council was never asked")
                        bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=[])
    ap.add_argument("--facts", nargs="*", default=[])
    ap.add_argument("--mine")
    ap.add_argument("--checks")
    ap.add_argument("--first-council")
    ap.add_argument("--kg", default="data/kg")
    ap.add_argument("--wrong-seed", type=int, default=1)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--has", nargs=4, metavar=("SET", "MODEL", "COND", "on|off"))
    ap.add_argument("--try", dest="small", action="store_true")
    ap.add_argument("--want", nargs="*", default=[])
    ap.add_argument("--worlds", nargs="*", help="after a small try: the worlds that were run")
    ap.add_argument("--same", nargs=2)
    ap.add_argument("--at", nargs="*", help="with --same: corpus/world")
    ap.add_argument("--needed", action="store_true")
    a = ap.parse_args()
    if a.same:
        return Facts(a.checks, None, a.kg, a.wrong_seed).ask_same(*a.same, a.models, a.at)
    facts, sets, where_from = dict(x.split("=", 1) for x in a.facts), [], {}
    for x in a.set:
        name, where = x.split("=", 1)
        if a.has and name != a.has[0]:
            continue
        data, split, roots = where.split(":", 2)
        skip = 0 if name == "musique" else cut(name, a.skip)                 # nobody has looked at any question of MuSiQue
        R.sample = lambda *x, **k: sample(*x, **k)[skip:]
        q = R.Questions(name, data, split, roots.split(","), cut(name, a.first), a.seed, [a.has[1]] if a.has else a.models)
        q.data = {r["qid"]: r for r in read_jsonl(os.path.join(data, "questions.jsonl")) if r["qid"] in q.at}
        q.hit = R.wrong_facts(name, facts.get(name))
        q.alone = {} if a.has or a.small else {m: v for m in a.models if (v := alone(q, roots.split(","), m)) is not None}
        sets.append(q)
        where_from[name] = roots.split(",")
    if a.has:
        raise SystemExit(0 if sets and sets[0].there(a.has[1], (a.has[2], a.has[3] == "on")) else 3)
    if a.small:
        raise SystemExit(6 if R.small_try(sets, a) + asked(sets, a) else 0)
    files = {n: facts_file(p) for n, p in facts.items()}
    which = f"questions {a.skip + 1:,} to {a.first:,}" if a.skip else f"the first {a.first:,} questions"
    f = Facts(a.checks or "-", a.first_council, a.kg, a.wrong_seed)
    if a.needed:
        L = [f"# The needed facts, {which} of each set", ""] + f.needed(sets, files, a.models)
    else:
        named = {q.name: q for q in sets}
        every = [joined(EVERY, [named[CHAIN], named[OTHERS]])] if CHAIN in named and OTHERS in named else []
        main_sets = every + [q for q in sets if not every or q.name not in (CHAIN, OTHERS)]
        L = ["# Every agent", ""] + three_ways(main_sets, a.models) + [x for q in every for x in by_type(q, a.models)]
        L += ["# The readings", ""] + readings(main_sets, a.models, [q for q in sets if q.name == CHAIN], f"{which} of each set"
                                               + (f" (2WikiMultiHopQA: {len(named[CHAIN].qids)} chains and {len(named[OTHERS].qids)} of the other types)" if every else ""))
        L += won_back(main_sets, a.models) + not_by_heart(main_sets, a.models) + parts(main_sets, a.models)
        for q in sets:
            part = R.results(q, a.models)
            L += [f"# {title(q)}: {len(q.qids)} questions, right answers alone", *part[1:]] + by_state(q, a.models, states(q, files.get(q.name)))
        L += ["# What the council did", ""] + f.needed(sets, files, a.models) + f.gaps_filled(sets, files, a.models) + fills(sets, a.models)
        L += f.all_facts(a.models) + R.requests(sets, a.models)
        if a.mine:
            L += screens(sets, where_from, a.models) + cost(a.mine, sets, a.models)
    text = "\n".join(L)
    print(text)
    if a.out:
        part = f"{a.out}.{os.getpid()}.part"
        with open(part, "w", encoding="utf-8") as fo:
            fo.write(text + "\n")
        os.replace(part, a.out)
        print(f"[report] {a.out}")


if __name__ == "__main__":
    main()
