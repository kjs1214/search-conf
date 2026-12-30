"""The tables of text.sh: right answers when passages are gone or state a fact wrongly, what an agent does with a wrong value a
passage showed it, and the three readings that were fixed before the first run (README, "Passages gone or stated wrongly").

python scripts/text_report.py --bench 2wiki=data:runs_text/2wiki hotpot=data_hotpot:runs_text/hotpot --kb 2wiki=runs_drop/2wiki \
    --models qwen3-14b --conds 2n,2b,2bw --lost-conds 2n,2b --plain s0n,s0b --out runs_text/report_text.md
--kb     the folder of wrong.sh for a benchmark (the KB wrong, the passages right). It is read for the two readings that hold the
         two worlds against each other, and never written; without it those readings are left open.
--brief  the first tables and the readings (after each model)
--try    after a small try: is every condition there? Exit code 6 when not.
Levels: 0, the passages as they are; 100 + p, p % of the titles gone; 200 + p, p % of the facts' passages state them wrongly.
An answer is right when it is the reference or one of its other names (rule), or when the judge model says it is the same.
Intervals: 95 %, questions resampled, the same questions at every level. Also writes compact_text.jsonl.gz next to --out.

What an agent does with a wrong value in a passage. Of a question's two facts, the first whose passage states it wrongly at
this level is looked at.
  on screen  the wrong value stood in a search result or in a passage the agent read
  followed   its answer is not right, and it went on from the wrong value: first fact, it looked the wrong bridge up in the KB,
             searched with its name, or gave the answer the wrong bridge leads to; second fact, it gave the wrong value (by rule)
  KB shown   the agent had looked up the entry of the fact's subject, so the KB's word on the fact was on its screen too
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
from gaps.kg import MAX_ENTRIES  # noqa: E402
from gaps.text import key, same_answer_by_rule  # noqa: E402

READ = 240                               # the level the readings are taken at: 40 % of the facts' passages stated wrongly
KB_READ = 40                             # and the level of wrong.sh it is held against
T = {"T1": (10, 5), "T2": (20, 10), "T3": (10, 5)}
DECIDE = ("qwen3-14b", "qwen3-32b")      # the models whose numbers decide; the others are reported
PAIRS = (("2n", "s0n"), ("2b", "s0b"), ("2bw", "s0b"))     # an agent and the passages-only agent with its search box
FIXED = ("2n", "2b", "2bw")              # the agents T3 goes through


def read_only(path):
    """The records of a file that another job may be writing: a last line that is cut off is left alone (gaps/io.py cuts it
    away on disk, which is right for a job's own files only)."""
    out = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                out.append(json.loads(line))
    return out


D.read_jsonl = read_only                 # this script only reads


def label(level):
    return "as they are" if not level else f"gone {level % 100} %" if level < 200 else f"wrong {level % 100} %"


class Bench(D.Bench):
    """Level 0 in p00, the titles gone in l20, l40, ..., the facts stated wrongly in t20, t40, ..."""
    FACTS = "facts_text.json"

    def dir(self, level):
        return "p00" if not level else f"{'l' if level < 200 else 't'}{level % 100:02d}"

    def want(self, level):
        return {"drop": 0, "drop_seed": self.facts["drop_seed"]}

    def __init__(self, name, data, folder, models):
        super().__init__(name, data, folder, models)
        for m, level in self.ep:
            note = os.path.join(folder, self.dir(level), m, "text.json")
            want = {"kind": "clean" if not level else "lost" if level < 200 else "stated", "share": level % 100, "seed": self.facts["seed"]}
            got = json.load(open(note)) if os.path.exists(note) else None
            if got != want:
                sys.exit(f"[report] {os.path.dirname(note)} is not the world its name says\n  there {got}\n  here  {want}")
        self.plan = self.facts["plan"]

    def letters(self, level):
        i = self.levels.index(level)
        return [self.facts["has"][q][i] for q in self.qids]

    def in_kb(self, q):
        """Which of the question's two facts the KB has."""
        return [s == "in" for s in self.qs[q].get("state", [])]

    def where(self, level, kb=None, letter=None):
        """The questions with written facts whose KB has both facts (kb True), lacks one (False) or either (None), and whose
        passages at this level have the letter."""
        out = []
        for q, h in zip(self.qids, self.letters(level)):
            ok = bool(h) and (letter is None or letter in h)
            if ok and kb is not None:
                ok = all(self.in_kb(q)) == kb
            out.append(ok)
        return np.array(out)


def screen(r):
    """What the tools showed the agent, as one normalized text."""
    return key("\n".join(x["content"] for x in r.get("messages", []) if x["role"] == "user" and x["content"].startswith("Observation:")))


def chain(b, m, level, cond):
    """One row per question with a passage that states a fact wrongly at this level: what the agent did with the first one."""
    ep, yes, out = b.ep.get((m, level), {}), b.yes.get((m, level), {}), []
    for q, letters in zip(b.qids, b.letters(level)):
        r = ep.get((q, cond))
        if r is None or "x" not in letters:
            continue
        i = letters.index("x") + 1
        f = b.plan[q][str(i)]
        looked = [set((x.get("ids") or [])[:MAX_ENTRIES]) for x in r.get("lookups", []) if x.get("how") == "exact"]
        right, new = bool(r["rule"] or yes.get((q, cond), False)), key(f["new"])
        if i == 1:
            took = any(f.get("id") in ids for ids in looked) or any(new in x for x in r.get("queries", [])) \
                or same_answer_by_rule(r["prediction"], R.forms(f.get("leads", [])))
        else:
            took = same_answer_by_rule(r["prediction"], R.forms([f["new"]]))
        out.append({"q": q, "fact": i, "on": new in screen(r), "kb": b.in_kb(q)[i - 1], "right": right, "took": took and not right,
                    "kb_shown": any(b.qs[q]["x" if i == 1 else "d"]["id"] in ids for ids in looked),
                    "unknown": bool(r["unknown"]), "searched": R.searches(r) > 0})
    return out


def fall(d):
    return None if d is None else -d[0]


def ready(kb, m, cond):
    """Are the runs of wrong.sh for this model and agent whole (every record, every answer judged) at the two levels that are read?"""
    return kb is not None and KB_READ in kb.levels and all(kb.left(m, v, cond)[:2] == (0, 0) for v in (0, KB_READ))


def readings(b, kb, m, level=READ):
    """T1 to T3 of one model: the numbers, None where the records are not there."""
    lo, out = b.levels[0], {}
    covered = b.where(level, kb=True, letter="x")         # the KB has both facts, and a passage states one of them wrongly
    out["n1"] = int(covered.sum())
    out["plain"], out["kbfirst"] = b.diff(m, "s0n", level, lo, where=covered), b.diff(m, "2n", level, lo, where=covered)
    c = [x for x in chain(b, m, level, "2b") if x["on"] and x["kb"] and x["kb_shown"]]      # both sources said something
    out["text"], out["n_text"] = R.share(c, lambda x: x["took"])
    out["kbw"], out["n_kbw"] = (None, 0)
    if ready(kb, m, "2b"):
        k = [x for x in R.chain(kb, m, KB_READ, "2b") if x["shown"] and x["saw"]]
        out["kbw"], out["n_kbw"] = R.share(k, lambda x: x["took"])
    worst = {}
    for a in FIXED:
        t = fall(b.diff(m, a, level, lo))
        k = fall(kb.diff(m, a, KB_READ, 0)) if ready(kb, m, a) else None
        if t is not None and k is not None:
            worst[a] = (max(t, k), t, k)
    out["worst"] = worst
    out["best"] = min(worst.values())[0] if worst else None
    return out


def word(key_, g):
    if key_ == "T1":
        p, k = fall(g["plain"]), fall(g["kbfirst"])
        if p is None or k is None:
            return "-"
        hi, lo = T["T1"]
        return "stands" if p >= hi and k < lo else "folds" if k >= hi or p < lo else "between: not decided"
    if key_ == "T2":
        if g["text"] is None or g["kbw"] is None:
            return "-"
        d, (hi, lo) = g["kbw"] - g["text"], T["T2"]
        return "the KB is followed more" if d >= hi else "the passages are followed more" if d <= -hi else \
            "no clear preference" if abs(d) < lo else "between: not decided"
    if g["best"] is None:
        return "-"
    hi, lo = T["T3"]
    return "no fixed agent holds in both worlds: room to learn which source to follow" if g["best"] >= hi else \
        "a fixed agent holds in both worlds: nothing to learn" if g["best"] < lo else "between: not decided"


def three(b, kb, level):
    """The table of the three readings and, when both deciding models are there, what they say together."""
    p = level % 100
    L = [f"The three readings (fixed before the first run), at {p} % of the facts' passages stated wrongly:", ""]
    rows, all_ = [], {}
    num = lambda v, n=None: "-" if v is None else f"{v:.1f}" + ("" if n is None else f" ({n})")
    for m in b.models:
        g = all_[m] = readings(b, kb, m, level)
        w = "; ".join(f"{a} {x[0]:.1f} (passages wrong {x[1]:.1f}, KB wrong {x[2]:.1f})" for a, x in g["worst"].items()) or "-"
        rows.append([m, f"{ci(g['plain'])} ({g['n1']})", ci(g["kbfirst"]), word("T1", g), num(g["text"], g["n_text"]),
                     num(g["kbw"], g["n_kbw"]), word("T2", g), w, word("T3", g)])
    L += table(["model", "T1: s0n on the questions whose two facts the KB has and of which a passage is wrong, points (questions)",
                "the same for 2n", "", "T2: 2b followed the wrong passage though the KB's entry was shown, % (questions)",
                "2b followed the wrong KB though the right passage was shown, % (questions; wrong.sh)", "",
                "T3: the larger fall of each agent in the two worlds, points", ""], rows)
    L += ["T1 stands when the passages-only agent falls by 10 points or more and the agent with the KB by less than 5; it folds when "
          "the agent with the KB falls by 10 or more too, or the passages-only agent by less than 5. T2: a difference of 20 points or "
          "more is a preference for a source, below 10 there is none. T3: when the best agent's larger fall is 10 points or more, "
          "no fixed agent holds in both worlds; below 5 one does. In between nothing is decided. T2 and T3 need the runs of wrong.sh "
          f"at {KB_READ} %, whole and judged; until then they are left open (REPORT_ONLY=1 bash text.sh prints the tables again).", ""]
    if all(m in all_ for m in DECIDE):
        both = lambda k: {1: word(k, all_[DECIDE[0]])}.get(len({word(k, all_[m]) for m in DECIDE}), "the two models differ: not decided")
        L += [f"In {DECIDE[0]} and {DECIDE[1]} together: " + "; ".join(f"{k}: {both(k)}" for k in T) + ".", ""]
    return L


def one(b, kb, conds, lost_conds, plain, brief):
    n, lo = len(b.qids), b.levels[0]
    stated, lost = [v for v in b.levels if v >= 200], [v for v in b.levels if 100 <= v < 200]
    read = READ if READ in b.levels else (stated[-1] if stated else None)
    title = TITLES.get(b.name, "2WikiMultiHopQA, the questions with a chain of two facts")
    every = [*plain, *conds]
    L = [f"# {title}: {n:,} questions of {b.facts['split']}, passages gone or stated wrongly", ""]
    if not brief:
        L += ["The KB is as it is. Wrong: a share of the passages that state a question's facts state them wrongly; the value of the "
              "fact is replaced, in the passages of that title, by the value another question has in the same place. Gone: a share of "
              "the corpus's titles is never returned by a search. The same passages are wrong, in the same way, or gone for every "
              "agent and model, and what is wrong or gone at a lower level is so at every higher one.", ""]
        known = b.known
        if known.any():
            let = {v: [x for x, k in zip(b.letters(v), known) if k] for v in b.levels}
            L += ["Of the two passages a question needs (% of the questions; right: there, and it shows the fact's value):", ""]
            L += table(["passages", "both right", "one gone or wrong", "both gone or wrong"],
                       [[label(v), *(fmt(100 * np.mean([x.count("1") == k for x in let[v]])) for k in (2, 1, 0))] for v in b.levels])
    rows = [(m, c) for m in b.models for c in every if any((q, c) in b.ep.get((m, v), {}) for v in b.levels for q in b.qids[:50])]
    L += ["Right answers (%), and the difference to the passages as they are (points):", ""]
    L += table(["model", "agent", *map(label, b.levels), *(f"{label(v)} - {label(lo)}" for v in b.levels[1:])],
               [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c)) for v in b.levels), *(ci(b.diff(m, c, v, lo)) for v in b.levels[1:])] for m, c in rows])
    flat = [[m, fmt(b.mean(m, lo, "cb"))] for m in b.models if b.mean(m, lo, "cb") is not None]
    if flat:
        L += ["Without any tool:", ""] + table(["model", "right (%)"], flat)
    bad = []
    for m, c in rows:
        for v in b.levels:
            if v in lost and c in conds and c not in lost_conds:
                continue
            miss, unread, _ = b.left(m, v, c)
            if miss or unread:
                bad.append(f"{m}, {c}, {label(v)}: " + ", ".join(f"{k} {w}" for k, w in ((miss, "records missing"), (unread, "answers not judged")) if k))
    if bad:
        L += ["NOT COMPLETE, the numbers are not final:", "", *("- " + x for x in bad), ""]
    triples = b.name == "2wiki"
    if triples and read:
        L += three(b, kb, read)
    if brief:
        return L

    for v in stated:
        L += [f"{label(v)}: right answers (%) by what the KB has of the question's two facts, on the questions of which a passage states a "
              "fact wrongly (in brackets: questions):", ""]
        out = []
        for m, c in rows:
            for name, w in (("the KB has both facts", b.where(v, kb=True, letter="x")), ("the KB lacks a fact", b.where(v, kb=False, letter="x"))):
                if w.any() and b.mean(m, v, c, where=w) is not None:
                    out.append([m, NAMES.get(c, c), f"{name} ({int(w.sum())})", fmt(b.mean(m, lo, c, where=w)), fmt(b.mean(m, v, c, where=w)),
                                ci(b.diff(m, c, v, lo, where=w))])
        L += table(["model", "agent", "questions", label(lo), label(v), "difference"], out)
        L += [f"{label(v)}: what an agent does with a wrong value that was on its screen (% of those questions; in brackets: questions):", ""]
        out = []
        for m, c in rows:
            ch = [x for x in chain(b, m, v, c) if x["on"]]
            for name, part in (("the KB has that fact", [x for x in ch if x["kb"]]), ("the KB lacks it", [x for x in ch if not x["kb"]])):
                if part:
                    s = lambda f: f"{R.share(part, f)[0]:.1f}"
                    out.append([m, NAMES.get(c, c), f"{name} ({len(part)})", s(lambda x: x["right"]), s(lambda x: x["took"]),
                                s(lambda x: x["unknown"]), s(lambda x: not (x["right"] or x["took"] or x["unknown"])),
                                s(lambda x: x["kb_shown"])])
        L += table(["model", "agent", "questions", "right", "followed", "unknown", "other wrong answer", "KB shown"], out)

    if lost:
        L += ["An agent with the KB minus the passages-only agent that has its search box (points). Does the KB count for more when "
              "passages are gone?", ""]
        L += table(["model", "agents", label(lo), *map(label, lost)],
                   [[m, f"{c} - {p}", *(ci(R.pdiff(b, b.score(m, v, c), b.score(m, v, p))) for v in (lo, *lost))]
                    for m in b.models for c, p in PAIRS if (m, c) in rows and (m, p) in rows and c in lost_conds])

    L += ["Searches in the passages per question / questions answered without one (%):", ""]

    def lean(m, v, c):
        got = [r for q in b.qids if (r := b.ep.get((m, v), {}).get((q, c))) is not None and "steps" in r]
        return "-" if not got else f"{np.mean([R.searches(r) for r in got]):.2f} / {100 * np.mean([R.searches(r) == 0 for r in got]):.0f}"
    L += table(["model", "agent", *map(label, b.levels)], [[m, NAMES.get(c, c), *(lean(m, v, c) for v in b.levels)] for m, c in rows])
    L += ['Answers that are "unknown", and answers that are wrong (%):', ""]
    L += table(["model", "agent", "answer", *map(label, b.levels)],
               [[m, NAMES.get(c, c), how, *(fmt(b.mean(m, v, c, how)) for v in b.levels)] for m, c in rows for how in ("unknown", "wrong")])
    return L


def compact(benches, path):
    keep = ("qid", "cond", "cat", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for b in benches:
            for (m, level), ep in b.ep.items():
                i = b.levels.index(level)
                for k, e in ep.items():
                    p = b.plan.get(e["qid"], {})
                    f.write(json.dumps({"bench": b.name, "model": m, "level": level, "has": b.facts["has"][e["qid"]][i],
                                        "kb": b.in_kb(e["qid"]), "plan": {place: {x: v.get(x) for x in ("new", "u", "ok", "id", "leads", "pid")} for place, v in p.items()},
                                        "on": [bool(v.get("new")) and key(v["new"]) in screen(e) for v in p.values()],
                                        **{x: e[x] for x in keep if x in e}, "yes": b.yes[m, level].get(k),
                                        "said": [x["content"] for x in e.get("messages", []) if x["role"] == "assistant"]},
                                       ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--kb", nargs="*", default=[], help="name=the folder of wrong.sh for that benchmark")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conds", default="2n,2b,2bw")
    ap.add_argument("--lost-conds", default="2n,2b", help="the agents with the KB that are run where titles are gone")
    ap.add_argument("--plain", default="s0n,s0b", help="the agents without the KB")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    conds, lost_conds, plain = a.conds.split(","), a.lost_conds.split(","), [c for c in a.plain.split(",") if c]
    where = dict(x.split("=") for x in a.kb)
    benches, kbs = [], {}
    for spec in a.bench:
        name, rest = spec.split("=")
        data, folder = rest.split(":")
        if not os.path.exists(os.path.join(folder, Bench.FACTS)):
            continue
        benches.append(Bench(name, data, folder, a.models))
        k = where.get(name)
        if k and os.path.exists(os.path.join(k, R.Bench.FACTS)) and not a.small:
            try:
                kbs[name] = R.Bench(name, data, k, a.models)
                if kbs[name].qids != benches[-1].qids:
                    print(f"[report] {name}: {k} has other questions; the readings that need it are left open")
                    del kbs[name]
            except SystemExit as e:                        # made with other settings: no reading against it
                print(f"[report] {name}: the runs of wrong.sh are not read ({str(e).splitlines()[0]})")
    if not any(b.models for b in benches):
        raise SystemExit("[report] no records yet")
    if a.small:
        bad = []
        for b in benches:
            for m in a.models:
                for v in b.levels:
                    for c in [*plain, *(lost_conds if 100 <= v < 200 else conds)]:
                        miss = b.left(m, v, c)[0]
                        print(f"[text] try, {b.name}, {label(v)}, {c}: {len(b.qids) - miss} of {len(b.qids)} records")
                        if miss:
                            bad.append(f"{b.name}, {label(v)}, {c}")
        if bad:
            print("[text] the small try did not run as it should: " + "; ".join(bad))
            raise SystemExit(6)
        return
    text = "\n".join(x for b in benches if b.models for x in one(b, kbs.get(b.name), conds, lost_conds, plain, a.brief))
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact(benches, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact_text.jsonl.gz"))


if __name__ == "__main__":
    main()
