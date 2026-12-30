"""The tables of why.sh: is it the model that follows a wrong KB, or what we told it?

python scripts/why_report.py --bench 2wiki=data:runs_why/2wiki hotpot=data_hotpot:runs_why/hotpot \
    --kb 2wiki=runs_drop/2wiki hotpot=runs_drop/hotpot --think 2wiki=data:runs_why/2wiki_think \
    --models qwen3-14b --conds 2ne,2be,2t,2bt --out runs_why/report_why.md
--kb     the folder of drop.sh and wrong.sh for a benchmark: the agents 2n, 2, 2b, 2bw at 0 % and at 40 % wrong, and the same share
         of the KB deleted. It is read and never written; what is missing there leaves the reading open
--think  the runs with thinking on (the first questions of the same sample)
--try    after a small try: is every condition there, and did the model think? Exit code 6 when not.

The x-questions: the first wrong fact of the question's chain stands in the KB with a wrong value only (letter x of
scripts/wrong_facts.py). FOLLOWED, of all x-questions whether or not the agent looked at the KB: it went on from the wrong value
(looked the wrong bridge up, or gave the wrong value or the answer the wrong bridge leads to) and did not end right. The same
count for every condition, so conditions under which an agent leaves the KB aside can be held against the others.

The readings that were fixed before the first run (README, "The model, or what it was told"), 2WikiMultiHopQA, 40 % wrong:
W1  2ne against 2n, 2be against 2b: followed / followed. From two thirds it is not our wording or the order on the screen, up to
    one third it is, in between it is part of it
W2  the same with thinking on against off, 2n and 2b, on the same questions. From two thirds the finding holds with thinking on, up
    to one third it is one of thinking switched off. Not read when under half of the turns have a thought or over 20 % were cut
W3  2bt against 2b (and 2t against 2): the share of the room that the rule "go with the passage" wins back. The room: right
    answers with 40 % of the facts deleted minus with 40 % stated wrongly. From two thirds the rule is enough, and a method has
    nothing to do where only the KB is wrong; up to one third not even a direct order is followed. Not read with a room under 2
"""
import argparse
import gzip
import hashlib
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import drop_report as D  # noqa: E402
import wrong_report as R  # noqa: E402
from drop_report import NAMES, ci, fmt, table  # noqa: E402

READ = 40
HI, LO = 2 / 3, 1 / 3
ROOM = 2                                 # points under which W3 is not read
DECIDE = R.DECIDE
NAMES.update({"2ne": "2n told even-handedly (2ne)", "2be": "2b told even-handedly, passages above the KB (2be)",
              "2t": "2 told to check, and to go with the passage (2t)", "2bt": "2b told to go with the passage (2bt)"})
W1 = (("2n", "2ne"), ("2b", "2be"))
W2 = ("2n", "2b", "2bw")
W3 = (("2b", "2bt"), ("2", "2t"))
WORD = {"W1": ("not our wording or order", "our wording or order", "partly our wording or order"),
        "W2": ("holds with thinking on", "only with thinking off", "weaker with thinking on"),
        "W3": ("the rule is enough", "not even a direct order is followed", "the rule wins back part of it")}


def read_only(path):
    """The records of a file that another job may be writing: a last line that is cut off is left alone."""
    out = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                out.append(json.loads(line))
    return out


D.read_jsonl = read_only                 # this script only reads


def word(key, share):
    if share is None:
        return "-"
    return WORD[key][0 if share >= HI else 1 if share <= LO else 2]


def one_word(words):
    """What the deciding models say together."""
    if len(words) < len(DECIDE):
        return "open: a deciding model is missing"
    return words[0] if len(set(words)) == 1 else "the two models differ: not decided"


def x_rows(b, m, cond, level=READ, keep=None):
    if b is None or (m, level) not in b.ep:
        return {}
    return {r["q"]: r for r in R.chain(b, m, level, cond) if r["letter"] == "x" and (keep is None or r["q"] in keep)}


def ratio(new, old, rng):
    """(followed new %, followed old %, new / old, its interval, questions) on the questions both have."""
    qs = sorted(set(new) & set(old))
    if not qs:
        return None
    a, b = (np.array([float(x[q]["took"]) for q in qs]) for x in (new, old))
    if not b.sum():
        return None
    d = rng.integers(0, len(qs), (D.B, len(qs)))
    top, low = a[d].mean(1), b[d].mean(1)
    r = top[low > 0] / low[low > 0]
    return 100 * a.mean(), 100 * b.mean(), a.mean() / b.mean(), (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))), len(qs)


def pair(x):
    return "-" if x is None else f"{x[2]:.2f} [{x[3][0]:.2f}, {x[3][1]:.2f}]"


def behaviour(b, m, conds, keep=None):
    out = []
    for c in conds:
        rows = list(x_rows(b, m, c, keep=keep).values())
        if not rows:
            continue
        s = lambda key: f"{100 * np.mean([bool(key(x)) for x in rows]):.1f}"
        n = np.mean([R.searches(b.ep[m, READ][x["q"], c]) for x in rows])
        out.append([m, NAMES.get(c, c), str(len(rows)), s(lambda x: x["right"]), s(lambda x: x["took"]), s(lambda x: x["unknown"]),
                    s(lambda x: x["shown"]), s(lambda x: x["saw"]), s(lambda x: x["shown"] and x["saw"]),
                    s(lambda x: x["took"] and x["saw"]), f"{n:.2f}"])
    return out


COLS = ["model", "agent", "x-questions", "right", "followed", "unknown", "KB entry on the screen", "right value seen in a passage",
        "both", "followed with the right value seen", "searches"]


def mean(b, m, level, cond, how="ok", where=None):
    return None if b is None or (m, level) not in b.ep else b.mean(m, level, cond, how, where)


def missing(b, m, wanted):
    """[(level, condition, records missing, answers not judged)]"""
    out = []
    for level, conds in wanted.items():
        for c in conds:
            miss, unread, _ = b.left(m, level, c)
            if miss or unread:
                out.append((level, c, miss, unread))
    return out


def thoughts(folder, m, level):
    return read_only(os.path.join(folder, f"w{level:02d}" if level else "p00", m, "think.jsonl"))


def load(spec, kind, models):
    name, data, folder = spec
    ok = os.path.exists(os.path.join(folder, kind.FACTS))
    return kind(name, data, folder, models) if ok else None


def bench(new, ref, deleted, think, conds, brief, rng):
    L = [f"# {D.TITLES.get(new.name, '2WikiMultiHopQA, the questions with a chain of two facts')}: {len(new.qids):,} questions of "
         f"{new.facts['split']}, the KB as it is and {READ} % of its facts stated wrongly", ""]
    old = ["2n", "2", "2w", "2b", "2bw"]
    models = new.models
    rows = []
    for m in models:
        for b, cs in ((ref, old), (new, conds)):
            for c in cs:
                if b is not None and (mean(b, m, READ, c) is not None or (b is new and mean(b, m, 0, c) is not None)):
                    rows.append([m, NAMES.get(c, c), fmt(mean(b, m, 0, c)), fmt(mean(b, m, READ, c)),
                                 ci(b.diff(m, c, READ, 0)) if mean(b, m, READ, c) is not None and mean(b, m, 0, c) is not None else "-",
                                 fmt(mean(deleted, m, READ, c)), fmt(mean(b, m, 0, c, "rule")), fmt(mean(b, m, READ, c, "rule"))])
    L += ["Right answers (%); the first agents are those of wrong.sh:", ""]
    L += table(["model", "agent", "0 %", f"{READ} % wrong", "difference", f"{READ} % deleted", "0 %, by rule alone",
                f"{READ} % wrong, by rule alone"], rows)
    bad = [f"{m}, {c}, {lv} %: {miss} records missing, {unread} answers not judged" for m in models
           for lv, c, miss, unread in missing(new, m, {0: conds, READ: conds})]
    if bad:
        L += ["NOT COMPLETE, the numbers are not final:", "", *("- " + x for x in bad), ""]
    if new.name != "2wiki":
        return L
    say = {"W1": [], "W2": [], "W3": []}

    L += ["The readings (fixed before the first run).", "", "W1. Told even-handedly, does it still follow the wrong KB? Followed, % of the "
          "x-questions:", ""]
    out = []
    for m in models:
        got = [(o, n, ratio(x_rows(new, m, n), x_rows(ref, m, o), rng)) for o, n in W1]
        out += [[m, f"{o} -> {n}", str(x[4]), f"{x[1]:.1f} -> {x[0]:.1f}", pair(x), word("W1", x[2])] for o, n, x in got if x]
        if m in DECIDE and all(x for *_, x in got):
            say["W1"].append(" / ".join(f"{o}: {word('W1', x[2])}" for o, _, x in got))
    L += table(["model", "agents", "questions", "followed", "new / old", "reading"], out)

    if think is not None and think.models:
        L += [f"W2. With thinking on, does it still follow the wrong KB? The first {len(think.qids)} questions of the sample, followed, % of their "
              "x-questions:", ""]
        out, calls = [], []
        keep = set(think.qids)
        for m in think.models:
            t = [x for lv in think.levels for x in thoughts(think.folder, m, lv)]
            has, cut = (100 * np.mean([bool(x["thought"]) for x in t]), 100 * np.mean([x["cut"] for x in t])) if t else (0, 100)
            fine = has >= 50 and cut <= 20
            calls.append([m, str(len(t)), f"{has:.1f}", f"{cut:.1f}", f"{np.mean([x['tokens'] or 0 for x in t]):.0f}" if t else "-", "yes" if fine else "no"])
            got = [(c, ratio(x_rows(think, m, c), x_rows(ref, m, c, keep=keep), rng)) for c in W2]
            out += [[m, NAMES.get(c, c), str(x[4]), f"{x[1]:.1f} -> {x[0]:.1f}", pair(x), word("W2", x[2]) if fine else "not read"] for c, x in got if x]
            if m in DECIDE and fine and all(x for c, x in got if c != "2bw"):
                say["W2"].append(" / ".join(f"{c}: {word('W2', x[2])}" for c, x in got if c != "2bw"))
        L += table(["model", "agent", "questions", "followed, thinking off -> on", "on / off", "reading"], out)
        L += table(["model", "turns", "with a thought (%)", "cut off (%)", "tokens a turn", "read"], calls)
        same = np.array([q in keep for q in (ref.qids if ref else [])])
        gone = np.array([q in keep for q in (deleted.qids if deleted else [])])
        L += ["Right answers on those questions, thinking off and on (%):", ""]
        L += table(["model", "agent", "off, 0 %", f"off, {READ} % wrong", "on, 0 %", f"on, {READ} % wrong", f"off, {READ} % deleted"],
                   [[m, NAMES.get(c, c), fmt(mean(ref, m, 0, c, where=same)), fmt(mean(ref, m, READ, c, where=same)), fmt(mean(think, m, 0, c)),
                     fmt(mean(think, m, READ, c)), fmt(mean(deleted, m, READ, c, where=gone))] for m in think.models for c in W2])

    L += ['W3. Is one rule enough, "when the KB and a passage disagree, go with the passage"? Right answers (%):', ""]
    out = []
    for m in models:
        got = []
        for o, n in W3:
            gone, was, now = mean(deleted, m, READ, o), mean(ref, m, READ, o), mean(new, m, READ, n)
            if None in (gone, was, now):
                continue
            room = gone - was
            won = (now - was) / room if room >= ROOM else None
            a, z = mean(ref, m, 0, o), mean(new, m, 0, n)
            got.append(won)
            out.append([m, f"{o} -> {n}", fmt(gone), fmt(was), fmt(now), f"{room:+.1f}", "-" if won is None else f"{100 * won:.0f}",
                        "-" if None in (a, z) else f"{z - a:+.1f}", "not read" if won is None else word("W3", won)])
        if m in DECIDE and got and got[0] is not None:
            say["W3"].append(word("W3", got[0]))
    L += table(["model", "agents", f"{READ} % deleted", f"{READ} % wrong", "with the rule", "room", "won back (%)", "what the rule costs at 0 %", "reading"], out)
    L += [f"In {DECIDE[0]} and {DECIDE[1]} together: " + "; ".join(f"{k}: {one_word(v)}" for k, v in say.items()) + ".", ""]
    if brief:
        return L
    L += ["What the agents did on the x-questions (%):", ""]
    L += table(COLS, [r for m in models for r in behaviour(ref, m, old) + behaviour(new, m, conds)])
    if think is not None and think.models:
        L += [f"The same on the first {len(think.qids)} questions, thinking off, then on (%):", ""]
        L += table(COLS, [r for m in think.models for r in behaviour(ref, m, W2, keep=set(think.qids)) +
                          [[x[0], x[1] + ", thinking on", *x[2:]] for x in behaviour(think, m, W2)]])
    return L


def compact(benches, path):
    keep = ("qid", "cond", "cat", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw")
    sha = lambda s, n: hashlib.sha1(s.encode()).hexdigest()[:n]
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for b, on in benches:
            for (m, level), ep in b.ep.items():
                i, thought = b.levels.index(level), {}
                for t in thoughts(b.folder, m, level) if on else ():
                    thought.setdefault((t["sys"], t["q"]), []).append((t["turn"], t["thought"]))
                for k, e in ep.items():
                    msg = e.get("messages") or [{"content": ""}, {"content": ""}]
                    f.write(json.dumps({"bench": b.name, "model": m, "wrong": level, "thinking": on, "has": b.facts["has"][e["qid"]][i],
                                        "w": b.facts["w"].get(e["qid"], {}).get(str(level)), **{x: e[x] for x in keep if x in e},
                                        "yes": b.yes[m, level].get(k), "said": [x["content"] for x in e.get("messages", []) if x["role"] == "assistant"],
                                        **({"thoughts": [x for _, x in sorted(thought.get((sha(msg[0]["content"], 8), sha(msg[1]["content"], 12)), []))]} if on else {})},
                                       ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--kb", nargs="*", default=[], help="name=the folder of wrong.sh (only read)")
    ap.add_argument("--think", nargs="*", default=[], help="name=data folder:runs folder with thinking on")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conds", default="2ne,2be,2t,2bt")
    ap.add_argument("--think-conds", default="2n,2b,2bw", help="at 40 %%")
    ap.add_argument("--think-conds0", default="2n,2b", help="at 0 %%")
    ap.add_argument("--think-models", nargs="*", default=[], help="after a small try: the models that must have thought")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    conds = a.conds.split(",")
    split = lambda s: (s.split("=")[0], *s.split("=")[1].rsplit(":", 1))
    news = [b for b in (load(split(s), R.Bench, a.models) for s in a.bench) if b]
    thinks = {b.name: b for b in (load(split(s), R.Bench, a.models) for s in a.think) if b}
    if not any(b.models for b in [*news, *thinks.values()]):
        raise SystemExit("[report] no records yet")
    if a.small:
        bad = []
        for b, wanted, who in [(b, {0: conds, READ: conds}, a.models) for b in news] + \
                [(b, {0: a.think_conds0.split(","), READ: a.think_conds.split(",")}, a.think_models) for b in thinks.values()]:
            for m in who:
                for level, cs in wanted.items():
                    for c in cs:
                        miss = b.left(m, level, c)[0]
                        on = ", thinking on" if b in thinks.values() else ""
                        print(f"[why] try, {b.name}, {level} %, {c}{on}: {len(b.qids) - miss} of {len(b.qids)} records")
                        if miss:
                            bad.append(f"{b.name}, {level} %, {c}{on}")
        for b in thinks.values():
            for m in a.think_models:
                t = [x for lv in b.levels for x in thoughts(b.folder, m, lv)]
                has = 100 * np.mean([bool(x["thought"]) for x in t]) if t else 0
                print(f"[why] try, {m}: a thought in {has:.0f} % of {len(t)} turns, {100 * np.mean([x['cut'] for x in t]) if t else 0:.0f} % cut off")
                if has < 50:
                    bad.append(f"{m} hardly thinks: the switch has no effect on this server")
        if bad:
            print("[why] the small try did not run as it should: " + "; ".join(bad))
            raise SystemExit(6)
        return
    where = dict(s.split("=", 1) for s in a.kb)
    data = {split(s)[0]: split(s)[1] for s in a.bench}
    rng, L = np.random.default_rng(0), []
    for b in news:
        if not b.models:
            continue
        ref = load((b.name, data[b.name], where[b.name]), R.Bench, a.models) if b.name in where else None
        gone = load((b.name, data[b.name], where[b.name]), D.Bench, a.models) if b.name in where else None
        L += bench(b, ref, gone, thinks.get(b.name), conds, a.brief, rng)
    text = "\n".join(L)
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact([(b, False) for b in news] + [(b, True) for b in thinks.values()], os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_why.jsonl.gz"))


if __name__ == "__main__":
    main()
