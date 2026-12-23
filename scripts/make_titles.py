"""One readable name per Wikidata5M entity. Run once by the authors; its output is resources/titles.xz.

wikidata5m_entity.txt lists, for every entity, the titles of the Wikipedia pages that lead to it (its page and all
redirects, plus lower-cased copies) in no order: the first name of the United States is "united stated". A KB that
shows such a name cannot be used by a reader who has to look the entity up again. The name kept here is
  1. the title of the entity's page in the Wikipedia of August 2019 (KILT's knowledge source; Wikidata5M is of July
     2019). An id with several pages in it gets the longest page;
  2. for the ids without one (3%): the listed name that comes first in the entity's own description
     (wikidata5m_text.txt), else the first listed name that is not all lower case.

python scripts/make_titles.py --alias wikidata5m_alias.tar.gz --text wikidata5m_text.txt.gz \
    --pages pages.tsv --out resources/titles.xz
pages.tsv: id <TAB> title <TAB> page length, from https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json
titles.xz: a JSON header line, then one uint16 per line of wikidata5m_entity.txt (which of the listed names it is;
65535: none of them), then for those lines the names themselves, one per line.
"""
import argparse
import gzip
import json
import lzma
import re
import tarfile

import numpy as np

NONE = 65535


def from_description(names, text):
    cand = [n for n in names if n != n.lower()] or list(names)
    best = None
    for n in cand:
        i = text.find(n)
        if i >= 0 and (best is None or (i, -len(n)) < best[0]):
            best = ((i, -len(n)), n)
    if best and best[0][0] < 300:
        return best[1]
    plain = [n for n in cand if not re.match(r"[A-Z][a-z]+:\S", n)]
    return (plain or cand)[0]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--alias", "--text", "--pages", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    page = {}
    for line in open(a.pages, encoding="utf-8"):
        q, t, n = line.rstrip("\n").split("\t")
        if q not in page or int(n) > page[q][1]:
            page[q] = (t, int(n))
    idx, extra, need = [], {}, {}
    count = {"page": 0, "page, not listed": 0, "description": 0, "listed only": 0}
    with tarfile.open(a.alias) as t:
        for i, line in enumerate(t.extractfile("wikidata5m_entity.txt")):
            q, *names = line.decode("utf-8").rstrip("\n").split("\t")
            hit = page.get(q)
            if hit is None:
                need[q] = (i, names)
                idx.append(NONE)
            elif hit[0] in names[:NONE]:
                idx.append(names.index(hit[0]))
                count["page"] += 1
            else:
                idx.append(NONE)
                extra[i] = hit[0]
                count["page, not listed"] += 1
    idx = np.array(idx, dtype=np.uint16)
    with gzip.open(a.text, "rt", encoding="utf-8") as f:
        for line in f:
            q, _, text = line.partition("\t")
            if q in need:
                i, names = need.pop(q)
                idx[i] = names.index(from_description(names, text))
                count["description"] += 1
    for q, (i, names) in need.items():
        idx[i] = names.index(from_description(names, ""))
        count["listed only"] += 1
    order = np.flatnonzero(idx == NONE)
    assert sorted(extra) == order.tolist()
    head = json.dumps({"entities": len(idx), "explicit": len(order), "count": count})
    with lzma.open(a.out, "wb", preset=9 | lzma.PRESET_EXTREME) as f:
        f.write(head.encode() + b"\n" + idx.tobytes())
        f.write("\n".join(extra[int(i)] for i in order).encode("utf-8"))
    print(head)


if __name__ == "__main__":
    main()
