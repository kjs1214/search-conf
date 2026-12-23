"""HotpotQA questions that ask for a chain of two facts, X -> D -> answer, with both facts written down by people. Run once
by the authors; its output is resources/hotpot_chains.json.gz. No answer of any model was looked at for these rules.

R4C (Inoue et al., ACL 2020, https://github.com/naoya-i/r4c, CC0) gives for 4,588 HotpotQA questions the reasoning steps
three people wrote independently: (head, relation, tail), each with the article it was read from. A question is kept when
  1. it is of type "bridge" and its answer is not yes or no;
  2. for one order (X, D) of its two articles, at least two people wrote a step that names both X and D, and at least two
     a step with the answer from the article of D;
  3. it names X and does not name D, and the answer is neither of them;
  4. both titles are pages with a Wikidata id;
  5. someone wrote exactly "X | relation | D" from the article of X, and someone exactly "D | relation | answer" from the
     article of D. These two triples are the facts of the question.
An entity is named by its title, with or without what stands in parentheses, or by another name Wikidata5M lists for it.

python scripts/make_hotpot.py --r4c r4c/corpus --hotpot data_hotpot/raw --alias wikidata5m_alias.tar.gz --pages pages.tsv \
    --out resources/hotpot_chains.json.gz          (pages.tsv: see scripts/make_titles.py)
"""
import argparse
import gzip
import json
import os
import re
import sys
import tarfile
from collections import Counter

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from build_hotpot import questions  # noqa: E402
from gaps.text import loose, strip_paren  # noqa: E402


def plain(s):
    """A name without case, accents, punctuation and a leading article."""
    return re.sub(r"^(the|a|an) ", "", loose(s))


def written(s):
    """What a person wrote, without the quotes and full stops around it."""
    return re.sub(r"\s+", " ", s).strip(" \"'.,;")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--r4c", "--hotpot", "--alias", "--pages", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    steps = {}
    for name in ("train.json", "dev_csf.json"):
        with open(os.path.join(a.r4c, name), encoding="utf-8") as f:
            steps.update(json.load(f))
    qs = [q for q in questions(a.hotpot) if q["id"] in steps]
    assert len(qs) == len(steps)
    page = {}
    with open(a.pages, encoding="utf-8") as f:              # one page per id, the longest (as in scripts/make_titles.py)
        for line in f:
            q, t, n = line.rstrip("\n").split("\t")
            if q not in page or int(n) > page[q][1]:
                page[q] = (t, int(n))
    ids = {}
    for q, (t, _) in page.items():
        ids.setdefault(t, q)
    need, other = {ids[t] for q in qs for t in q["articles"] if t in ids}, {}
    with tarfile.open(a.alias) as t:
        for line in t.extractfile("wikidata5m_entity.txt"):
            q, *names = line.decode("utf-8").rstrip("\n").split("\t")
            if q in need:
                other[q] = names

    def names(title, f=loose, least=3):
        n = {f(x) for x in (title, strip_paren(title), *other.get(ids.get(title), ()))}
        return {x for x in n if len(x) >= least and (least < 3 or not x.isdigit())}

    def inside(ns, text):
        return any(f" {n} " in f" {text} " for n in ns)

    out, n = [], Counter()
    for q in qs:
        ans, asked = loose(q["answer"]), loose(q["question"])
        if q["type"] != "bridge" or ans in ("", "yes", "no"):
            n["1 a comparison"] += 1
            continue
        fits = []
        for x, d in (q["articles"], q["articles"][::-1]):
            xs, ds, link, last = names(x), names(d), 0, 0
            for person in steps[q["id"]]:
                said = [(t, loose(" ".join(s))) for t, _, s in person]
                link += any(inside(xs, s) and inside(ds, s) for _, s in said)
                last += any(t == d and inside({ans}, s) for t, s in said)
            if link >= 2 and last >= 2:
                fits.append((x, d, xs, ds))
        if not fits:
            n["2 fewer than two people wrote both steps"] += 1
            continue
        fits = [v for v in fits if inside(v[2], asked) and not inside(v[3], asked)]
        if not fits:
            n["3 the question does not name X, or names D"] += 1
            continue
        fits = [v for v in fits if ans not in v[2] | v[3]]
        if not fits:
            n["3 the answer is X or D"] += 1
            continue
        assert len(fits) == 1
        x, d, *_ = fits[0]
        if x not in ids or d not in ids:
            n["4 a title without an id"] += 1
            continue
        xs, ds, goal, one, two = names(x, plain, 2), names(d, plain, 2), plain(q["answer"]), None, None
        for person in steps[q["id"]]:
            for t, _, (h, r, o) in person:
                if one is None and t == x and plain(h) in xs and plain(o) in ds:
                    one = (h, r, o)
                if two is None and t == d and plain(h) in ds and plain(o) == goal:
                    two = (h, r, o)
        if not one or not two:
            n["5 nobody wrote exactly these two triples"] += 1
            continue
        n["kept"] += 1
        also = [written(two[0])] if written(two[0]) != written(one[2]) else []
        out.append({"qid": q["id"], "x": [ids[x], x, written(one[0])], "d": [ids[d], d, written(one[2]), *also],
                    "relations": [re.sub(r"\s+", " ", t[1]).strip() for t in (one, two)]})
    out.sort(key=lambda r: r["qid"])
    data = {"source": "https://github.com/naoya-i/r4c", "steps": len(steps), "count": dict(sorted(n.items())), "chains": out}
    with open(a.out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    print(json.dumps(data["count"], indent=1))


if __name__ == "__main__":
    main()
