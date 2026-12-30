"""The tables of drop.sh: right answers by the share of the KB's facts that is deleted.

python scripts/drop_report.py --bench 2wiki=data:runs_drop/2wiki hotpot=data_hotpot:runs_drop/hotpot --models qwen3-14b \
    --conds 2,2b,cog,tog2 --plain s0b --out runs_drop/report.md
--brief  only the first table of each benchmark (after each model)
--try    after a small try: is every condition there, and did the methods' code run? Exit code 6 when not.
An answer is right when it is the reference or one of its other names (rule), or when the judge model says it is the same.
The questions are a plain sample of the split, so nothing is weighted. Intervals: 95 %, questions resampled, the same
questions at every level. Also writes compact.jsonl.gz next to --out: the records without the texts of the tools.
With several models whose names give their sizes (qwen3-4b, qwen3-32b): how much further each falls than the largest one.
With questions of several types (scripts/build_all.py): the right answers by type; a question without written facts is not
in the tables that go by the facts the KB has.
"""
import argparse
import gzip
import json
import os
import re
import sys
import warnings

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from gaps.io import read_jsonl  # noqa: E402
from report import BENCH, ci, fmt, table  # noqa: E402

NAMES = {"cog": "Cognition on Graph", "tog2": "ToG-2", "2n": "agent, the tools and no rule (2n)",
         "2": "agent, the KB first (2)", "2r": "agent, back to the KB (2r)",
         "2b": "agent, KB and passages in every step (2b)", "s0": "agent, passages only (s0)",
         "s0b": "agent, passages only (s0b)", "cb": "no tools",
         "s0n": "agent, passages only, no rule (s0n)", "2w": "agent, the KB first, warned (2w)",
         "2bw": "agent, KB and passages in every step, warned (2bw)"}
HAS = {2: "both", 1: "one", 0: "none"}
TITLES = {**BENCH, "2wiki_all": "2WikiMultiHopQA, every type of question", "hotpot_all": "HotpotQA, every question"}
B = 2000
STOPPED = 20                             # % of a method's questions that its code may stop on before the report says so


class Bench:
    """The records of one benchmark: level -> model -> (question, condition) -> record."""
    FACTS = "facts.json"

    def dir(self, level):
        return f"p{level:02d}"

    def want(self, level):
        """What the run.json of a level's folder must say."""
        return {"drop": level, "drop_seed": self.facts["seed"]}

    def __init__(self, name, data, folder, models):
        self.name, self.folder = name, folder
        self.facts = json.load(open(os.path.join(folder, self.FACTS)))
        self.levels, self.qids = self.facts["levels"], list(self.facts["has"])
        self.has = {q: [h.count("1") for h in v] if v[0] else None for q, v in self.facts["has"].items()}    # None: no written facts
        qs = {q["qid"]: q for q in read_jsonl(os.path.join(data, "questions.jsonl")) if q["qid"] in self.has}
        self.qs = qs
        self.gold = {i: q["answer"] for i, q in qs.items()}
        self.group = [qs[i].get("group") or qs[i].get("type") or "" for i in self.qids]
        self.known = np.array([self.has[q] is not None for q in self.qids])
        self.ep, self.yes, self.models = {}, {}, []
        for m in models:
            for level in self.levels:
                d = os.path.join(folder, self.dir(level), m)
                if not os.path.exists(os.path.join(d, "run.json")):
                    continue
                cfg = json.load(open(os.path.join(d, "run.json")))
                want = {**self.want(level), "seed": self.facts["sample_seed"],
                        "questions": self.facts["questions"], "split": self.facts["split"], "flat": True}
                # (a folder made with fewer questions is read: its questions are the first of the present ones)
                if {k: cfg.get(k) for k in want} != want or cfg.get("n", 0) > self.facts["n"]:
                    sys.exit(f"[report] {d} was not made with the settings of {folder}/{self.FACTS}\n  there {cfg}\n  here  {want}")
                recs = [r for n in ("episodes.jsonl", "closed.jsonl") for r in read_jsonl(os.path.join(d, n)) if r["qid"] in self.has]
                if recs and m not in self.models:
                    self.models.append(m)
                self.ep[m, level] = {(r["qid"], r["cond"]): r for r in recs}
                self.yes[m, level] = {(r["qid"], r["cond"]): r["yes"] for r in read_jsonl(os.path.join(d, "judge.jsonl"))}
        self.rng = np.random.default_rng(0)
        self.draws = self.rng.integers(0, len(self.qids), (B, len(self.qids)))

    def score(self, m, level, cond, how="ok"):
        """Per question 1, 0, or nan without a record. how: ok (rule or judge), rule, unknown, wrong (an answer that is not
        right and not "unknown")."""
        ep, yes = self.ep.get((m, level), {}), self.yes.get((m, level), {})
        out = np.full(len(self.qids), np.nan)
        for i, q in enumerate(self.qids):
            r = ep.get((q, cond))
            if r is None:
                continue
            right = bool(r["rule"] or yes.get((q, cond), False))
            out[i] = {"ok": right, "rule": bool(r["rule"]), "unknown": bool(r["unknown"]), "wrong": not right and not r["unknown"]}[how]
        return out

    def mean(self, m, level, cond, how="ok", where=None):
        v = self.score(m, level, cond, how)
        if where is not None:
            v = v[where]
        return None if not len(v) or np.isnan(v).all() else float(100 * np.nanmean(v))

    def diff(self, m, cond, hi, lo, where=None, than=None):
        """Right answers at the level hi minus those at lo, with its interval; questions without both records are left out.
        where: on these questions only. than: minus the same difference of that model, on the questions both have."""
        d = 100 * (self.score(m, hi, cond) - self.score(m, lo, cond))
        if than is not None:
            d = d - 100 * (self.score(than, hi, cond) - self.score(than, lo, cond))
        if where is not None:
            d = np.where(where, d, np.nan)
        if np.isnan(d).all():
            return None
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)             # a resample without any of the questions
            boot = np.nanmean(d[self.draws], axis=1)
        return float(np.nanmean(d)), *np.percentile(boot[~np.isnan(boot)], [2.5, 97.5])

    def state(self, level, k):
        """The questions of which the KB has k of the two facts at this level (those with written facts)."""
        i = self.levels.index(level)
        return np.array([self.has[q] is not None and self.has[q][i] == k for q in self.qids])

    def left(self, m, level, cond):
        """Records that are missing, answers the judge has not read, and questions the method's code stopped on."""
        ep, yes = self.ep.get((m, level), {}), self.yes.get((m, level), {})
        recs = [ep[q, cond] for q in self.qids if (q, cond) in ep]
        unread = sum(1 for r in recs if not r["rule"] and not r["unknown"] and (r["qid"], cond) not in yes)
        return len(self.qids) - len(recs), unread, sum(1 for r in recs if r.get("host", {}).get("error"))


def use(b, m, level, cond):
    """Per question: calls of the model, readings of the KB, searches in the passages (None: the record does not say)."""
    recs = [r for (q, c), r in b.ep.get((m, level), {}).items() if c == cond]
    if not recs:
        return None
    host = "host" in recs[0]
    kb = np.mean([len(r["host"]["listed"]) if host else len(r["lookups"]) for r in recs])
    return np.mean([r["turns"] for r in recs]), kb, None if host else np.mean([len(r["queries"]) for r in recs])


def size(m):
    """The size a model's name gives: qwen3-4b -> 4.0, qwen2.5-32b-instruct -> 32.0; None when it gives none."""
    x = re.findall(r"(\d+(?:\.\d+)?)b(?![a-z0-9])", m)
    return float(x[-1]) if x else None


def one(b, conds, plain, brief):
    pc = lambda level: f"{level} %"
    n, lo, hi = len(b.qids), b.levels[0], b.levels[-1]
    known, groups = int(b.known.sum()), sorted(set(b.group))
    title = TITLES.get(b.name, "2WikiMultiHopQA, the questions with a chain of two facts")
    L = [f"# {title}: {n:,} questions of {b.facts['split']}", ""]
    if not brief:
        L += [f"A share of the KB's {b.facts['facts']:,} facts is deleted at random, the same facts for every method; what is "
              f"deleted at {b.levels[1] if len(b.levels) > 1 else hi} % is also deleted at every higher level. 0 %: the KB as it "
              "is, which already lacks facts." + ("" if known else " None of these questions has its facts written down, so "
              "there is no table by the facts the KB has."), ""]
    if known and not brief:
        L += ["Of the two facts a question needs, the KB has (% of the " + ("questions" if known == n else
              f"{known:,} questions whose two facts are written down, the chain questions") + "; a family fact that is still "
              "stated from the other side counts as there):", ""]
        L += table(["deleted", *HAS.values()], [[pc(v), *(fmt(100 * b.state(v, k)[b.known].mean()) for k in HAS)] for v in b.levels])
    rows = [(m, c) for m in b.models for c in conds if any((q, c) in b.ep.get((m, v), {}) for v in b.levels for q in b.qids[:50])]
    head = ["model", "method", *map(pc, b.levels), f"{pc(hi)} - {pc(lo)}"]
    L += ["Right answers (%):", ""]
    L += table(head, [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c)) for v in b.levels), ci(b.diff(m, c, hi, lo))] for m, c in rows])
    flat = [[m, NAMES.get(c, c), fmt(b.mean(m, lo, c))] for m in b.models for c in [*plain, "cb"] if b.mean(m, lo, c) is not None]
    if flat:
        L += ["Without the KB (the same at every level):", ""] + table(["model", "method", "right (%)"], flat)
    bad = []
    for m, c in rows:
        for v in b.levels:
            miss, unread, stopped = b.left(m, v, c)
            if miss or unread or 100 * stopped > STOPPED * (n - miss):
                bad.append(f"{m}, {c}, {pc(v)}: " + ", ".join(f"{k} {w}" for k, w in ((miss, "records missing"), (
                    unread, "answers not judged"), (stopped, "questions the method's code stopped on")) if k))
    if bad:
        L += ["NOT COMPLETE, the numbers above are not final:", "", *("- " + x for x in bad), ""]
    sizes = {m: size(m) for m in b.models}
    if len(b.models) > 1 and None not in sizes.values() and len(set(sizes.values())) == len(sizes):
        big = max(b.models, key=sizes.get)
        far = [[m, NAMES.get(c, c), ci(b.diff(m, c, hi, lo)), ci(b.diff(big, c, hi, lo)), ci(b.diff(m, c, hi, lo, than=big))]
               for c in dict.fromkeys(c for _, c in rows) for m in sorted(b.models, key=sizes.get) if m != big
               if b.diff(m, c, hi, lo, than=big) is not None]
        if far:
            L += [f"From {pc(lo)} to {pc(hi)}: how much further a model falls than the largest one, {big} (the same questions for "
                  "both; below zero: it falls further):", ""]
            L += table(["model", "method", "its fall", f"the fall of {big}", "difference"], far)
    if brief:
        return L
    if len(groups) > 1:
        L += ["Right answers (%) by the type of the question (in brackets: questions):", ""]
        rows_g = []
        for m, c in rows:
            for g in groups:
                w = np.array([x == g for x in b.group])
                rows_g.append([m, NAMES.get(c, c), f"{g} ({int(w.sum())})", *(fmt(b.mean(m, v, c, where=w)) for v in b.levels),
                               ci(b.diff(m, c, hi, lo, where=w))])
        L += table(["model", "method", "type", *map(pc, b.levels), f"{pc(hi)} - {pc(lo)}"], rows_g)
    L += ["Right by rule alone (%):", ""]
    L += table(head[:-1], [[m, NAMES.get(c, c), *(fmt(b.mean(m, v, c, "rule")) for v in b.levels)] for m, c in rows])
    cell = lambda m, v, c, k: "-" if not b.state(v, k).any() or b.mean(m, v, c, where=b.state(v, k)) is None else \
        f"{b.mean(m, v, c, where=b.state(v, k)):.1f} ({int(b.state(v, k).sum())})"

    def pooled(m, c, k):
        x = np.concatenate([b.score(m, v, c)[b.state(v, k)] for v in b.levels])
        return "-" if not len(x) or np.isnan(x).all() else f"{100 * np.nanmean(x):.1f} ({int((~np.isnan(x)).sum())})"
    if known:
        L += ["Right answers (%) by how many of the two facts the KB has at that level (in brackets: questions"
              + ("" if known == n else "; the chain questions only") + "):", ""]
        L += table(["model", "method", "the KB has", *map(pc, b.levels), "all levels"],
                   [[m, NAMES.get(c, c), HAS[k], *(cell(m, v, c, k) for v in b.levels), pooled(m, c, k)] for m, c in rows for k in HAS])
    L += ['Answers that are "unknown", and answers that are wrong (%):', ""]
    L += table(["model", "method", "answer", *map(pc, b.levels)],
               [[m, NAMES.get(c, c), how, *(fmt(b.mean(m, v, c, how)) for v in b.levels)] for m, c in rows for how in ("unknown", "wrong")])
    L += ["Per question: calls of the model / readings of the KB / searches in the passages (the methods search inside their "
          "own code, which is not counted):", ""]
    cut = lambda u: "-" if u is None else " / ".join("-" if x is None else f"{x:.1f}" for x in u)
    L += table(["model", "method", *map(pc, b.levels)], [[m, NAMES.get(c, c), *(cut(use(b, m, v, c)) for v in b.levels)] for m, c in rows])
    return L


def compact(benches, path):
    keep = ("qid", "cond", "cat", "prediction", "finish", "unknown", "rule", "turns", "steps", "lookups", "queries", "saw", "host")
    with gzip.open(path + ".part", "wt", encoding="utf-8") as f:
        for b in benches:
            group = dict(zip(b.qids, b.group))
            for (m, level), ep in b.ep.items():
                for k, e in ep.items():
                    f.write(json.dumps({"bench": b.name, "model": m, "deleted": level, "has": b.facts["has"][e["qid"]][b.levels.index(level)],
                                        "group": group[e["qid"]],
                                        **{x: e[x] for x in keep if x in e}, "yes": b.yes[m, level].get(k),
                                        "said": [x["content"] for x in e.get("messages", []) if x["role"] == "assistant"]},
                                       ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    print(f"[report] {path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="name=data folder:runs folder")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--conds", default="cog,tog2,2,2b")
    ap.add_argument("--plain", default="s0b", help="conditions without the KB, run at the first level only")
    ap.add_argument("--out")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--try", dest="small", action="store_true")
    a = ap.parse_args()
    conds, plain = a.conds.split(","), [c for c in a.plain.split(",") if c]
    benches = []
    for spec in a.bench:
        name, rest = spec.split("=")
        data, folder = rest.split(":")
        if os.path.exists(os.path.join(folder, "facts.json")):
            benches.append(Bench(name, data, folder, a.models))
    if not any(b.models for b in benches):
        raise SystemExit("[report] no records yet")
    if a.small:
        bad = []
        for b in benches:
            for m in a.models:
                for v in b.levels:
                    for c in [*conds, *(plain if v == b.levels[0] else [])]:
                        miss, unread, stopped = b.left(m, v, c)
                        n = len(b.qids) - miss
                        print(f"[drop] try, {b.name}, {v} %, {c}: {n} of {len(b.qids)} records, {stopped} stopped by an error in the method's code")
                        if miss or 2 * stopped > n:
                            bad.append(f"{b.name}, {v} %, {c}")
        if bad:
            print("[drop] the small try did not run as it should: " + "; ".join(bad))
            raise SystemExit(6)
        return
    text = "\n".join(x for b in benches if b.models for x in one(b, conds, plain, a.brief))
    print(text)
    if a.out and not a.brief:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        compact(benches, os.path.join(os.path.dirname(os.path.abspath(a.out)), "compact.jsonl.gz"))


if __name__ == "__main__":
    main()
