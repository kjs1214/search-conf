"""Questions and passages for lost.sh, from the development set of a benchmark: every question whose facts stand in
separate passages, and every passage of the set. No knowledge base is used.

python scripts/lost_data.py --bench musique --raw data_lost/raw/musique_ans_v1.0_dev.jsonl --out data_lost/musique
  corpus.jsonl      {"id", "title", "text"}: each different paragraph of the set once; the id is the line number
  questions.jsonl   {"qid", "bench", "cat", "choice", "question", "answer", "golds", "passages", "hops"}
      hops, in the order of the reasoning: {"title", "pid", "gone", "probe"}
        gone    the passages that leave when this hop is cut: every passage with that title, except those that other hops need
        probe   {"question", "golds"}: the fact of the hop asked alone (2wiki, musique); null for hotpot, which has no written facts
      choice  the answer is yes/no or one of the things the question names, so a guess is right half of the time: these
              questions are reported apart
  info.json         what was built, from which file

The order of the hops. musique: the single-hop questions as given. 2wiki: the evidence triples as given. hotpot: the two
passages as given, and for a bridge question the passage that holds the answer last.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.false import says  # noqa: E402
from gaps.lost import ask  # noqa: E402
from gaps.text import key, loose, strip_paren  # noqa: E402

VERSION = "l3"


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def title_of(name, titles):
    """The title among these that is this name: the same, or the same without the part in brackets. None when two fit."""
    for same in (lambda t: key(t) == key(name), lambda t: key(strip_paren(t)) == key(strip_paren(name)),
                 lambda t: loose(strip_paren(t)) == loose(strip_paren(name))):
        hit = [t for t in titles if same(t)]
        if hit:
            return hit[0] if len(hit) == 1 else None
    return None


def hotpot(d):
    paras = [(t, clean(" ".join(s.strip() for s in sents))) for t, sents in zip(d["context"]["title"], d["context"]["sentences"])]
    ctx = dict(paras)
    titles = list(dict.fromkeys(d["supporting_facts"]["title"]))
    hops = None
    if len(titles) == 2 and all(t in ctx for t in titles):
        if d["type"] == "bridge" and [says(f"{t}. {ctx[t]}", [d["answer"]]) for t in titles] == [True, False]:
            titles.reverse()
        hops = [dict(title=t, text=ctx[t], probe=None) for t in titles]
    return dict(qid=d["id"], question=clean(d["question"]), answer=d["answer"], golds=[d["answer"]], cat=d["type"],
                choice=d["type"] == "comparison", paras=paras, hops=hops, why="not two passages")


def twowiki(d):
    paras = [(t, clean(" ".join(s.strip() for s in sents))) for t, sents in d["context"]]
    ctx = dict(paras)
    sup = list(dict.fromkeys(t for t, _ in d["supporting_facts"]))
    hops, why = [], "fewer than two facts"
    for s, r, o in d["evidences"]:
        t = title_of(s, sup) or title_of(s, list(ctx))
        if t is None:
            hops, why = None, "a fact without its passage"
            break
        hops.append(dict(title=t, text=ctx[t], probe=dict(question=ask(t, r), golds=[o])))          # the title: it tells films of the same name apart
    if hops is not None and len(hops) < 2:
        hops = None
    return dict(qid=d["_id"], question=clean(d["question"]), answer=d["answer"], golds=[d["answer"]], cat=d["type"],
                choice=d["type"] in ("comparison", "bridge_comparison"), paras=paras, hops=hops, why=why)


def musique(d):
    by_idx = {p["idx"]: (p["title"], clean(p["paragraph_text"])) for p in d["paragraphs"]}
    steps = d["question_decomposition"]
    said = [s["answer"] for s in steps]
    fill = lambda t: re.sub(r"#(\d+)", lambda m: said[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(said) else m.group(0), t)
    other = list(d.get("answer_aliases") or [])
    hops = []
    for i, s in enumerate(steps):
        t, text = by_idx[s["paragraph_support_idx"]]
        sub = clean(fill(s["question"]))
        if " >> " in sub:                      # "Green >> performer": a subject and a relation
            subject, relation = sub.split(" >> ", 1)
            sub = ask(subject, relation)
        hops.append(dict(title=t, text=text, probe=dict(question=sub, golds=[s["answer"], *(other if i == len(steps) - 1 else [])])))
    return dict(qid=d["id"], question=clean(d["question"]), answer=d["answer"], golds=[d["answer"], *other], cat=f"{len(steps)}hop",
                choice=False, paras=list(by_idx.values()), hops=hops if len(steps) >= 2 else None, why="fewer than two facts")


def rows(bench, raw):
    if bench == "hotpot":
        import pyarrow.parquet as pq
        files = [raw] if os.path.isfile(raw) else sorted(glob.glob(os.path.join(raw, "**", "validation-*.parquet"), recursive=True))
        if not files:
            sys.exit(f"[lost-data] no validation parquet under {raw}")
        for f in files:
            for d in pq.read_table(f).to_pylist():
                yield hotpot(d)
    elif bench == "2wiki":
        import ijson
        with open(raw, "rb") as f:
            for d in ijson.items(f, "item"):
                yield twowiki(d)
    else:
        with open(raw, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield musique(json.loads(line))


def build(items, bench):
    """(passages, questions, why questions were left out)"""
    pid, by_title, passages = {}, collections.defaultdict(list), []
    for r in items:
        for t, x in r["paras"]:
            if (t, x) not in pid:
                pid[t, x] = len(passages)
                by_title[t].append(len(passages))
                passages.append({"id": len(passages), "title": t, "text": x})
    questions, out = [], collections.Counter()
    for r in items:
        if r["hops"] is None:
            out[r["why"]] += 1
            continue
        own = [pid[h["title"], h["text"]] for h in r["hops"]]
        if len(set(own)) < len(own):
            out["two facts in one passage"] += 1
            continue
        hops = [dict(title=h["title"], pid=p, gone=sorted(set(by_title[h["title"]]) - (set(own) - {p})), probe=h["probe"])
                for h, p in zip(r["hops"], own)]
        questions.append(dict(qid=r["qid"], bench=bench, cat=r["cat"], choice=r["choice"], question=r["question"], answer=r["answer"],
                              golds=list(dict.fromkeys(g for g in r["golds"] if g)), passages=own, hops=hops))
    return passages, questions, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["hotpot", "2wiki", "musique"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = lambda n: os.path.join(a.out, n)
    src = a.raw if os.path.isfile(a.raw) else sorted(glob.glob(os.path.join(a.raw, "**", "validation-*.parquet"), recursive=True))[0]
    made = sha(src)
    if all(os.path.exists(out(n)) for n in ("corpus.jsonl", "questions.jsonl", "info.json")):
        info = json.load(open(out("info.json")))
        if (info.get("version"), info.get("sha")) == (VERSION, made):
            print(f"[lost-data] {a.out} is ready: {info['questions']} questions, {info['passages']} passages")
            return
    passages, questions, left = build(list(rows(a.bench, a.raw)), a.bench)
    for name, recs in (("corpus.jsonl", passages), ("questions.jsonl", questions)):
        with open(out(name + ".part"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(out(name + ".part"), out(name))
    for stale in ("e5.index", "hash.index", "corpus.jsonl.offsets.npy", "corpus.own.json"):      # they belong to the passages before
        if os.path.exists(out(stale)):
            os.remove(out(stale))
    cats = collections.Counter(q["cat"] for q in questions)
    info = {"version": VERSION, "bench": a.bench, "sha": made, "passages": len(passages), "questions": len(questions),
            "choice": sum(q["choice"] for q in questions), "cats": dict(cats), "left_out": dict(left)}
    json.dump(info, open(out("info.json"), "w"), indent=1)
    print(f"[lost-data] {a.bench}: {len(questions)} questions ({', '.join(f'{k} {v}' for k, v in sorted(cats.items()))}), "
          f"{info['choice']} of them a choice; {len(passages)} passages; left out: {dict(left) or 'none'}", flush=True)


if __name__ == "__main__":
    main()
