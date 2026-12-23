"""Wikidata ids of the dev chain questions, and the other names the benchmark accepts for their answers. Run once by the
authors; its output is resources/dev_ids.json.gz. Source: the authors' release with ids (data_ids_april7.zip, linked
from https://github.com/Alab-NII/2wikimultihop, Apache-2.0); everything else about the questions comes from dev.json.

python scripts/make_ids.py --zip data_ids_april7.zip --out resources/dev_ids.json.gz
"""
import argparse
import gzip
import hashlib
import json
import zipfile


def is_chain(d):
    """Two facts, and the first leads to the second: read off the ids. The two facts may write the entity between them
    differently ("Philip V" / "Philip V of Spain")."""
    ev = d["evidences_id"]
    return (d["type"] in ("compositional", "inference") and len(ev) == 2 and ev[0][2] == ev[1][0]
            and len({t for t, _ in d["supporting_facts"]}) == 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    with z.open("dev.json") as f:
        dev = json.load(f)
    ids, kind = {}, ("compositional", "inference")
    assert all(is_chain(d) for d in dev if d["type"] in kind), "every question of these two types is a chain"
    for d in dev:
        if is_chain(d):
            (x, r1, b), (b2, r2, y) = d["evidences_id"]
            assert [r1, r2] == [e[1] for e in d["evidences"]] and d["entity_ids"] == f"{x}_{b}"
            y = y if y.startswith("Q") else None
            assert y == d["answer_id"] or (y is None and not d["answer_id"])
            ids[d["_id"]] = [x, b, y]
    want, names = {v[2] for v in ids.values() if v[2]}, {}
    with z.open("id_aliases.json") as f:
        for line in f:
            r = json.loads(line)
            if r["Q_id"] in want:
                names[r["Q_id"]] = sorted({*names.get(r["Q_id"], []), *r["aliases"], *r["demonyms"]})
    out = {"source": "data_ids_april7.zip", "sha256": hashlib.sha256(open(a.zip, "rb").read()).hexdigest(),
           "ids": ids, "names": names}
    with open(a.out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(json.dumps(out, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    print(len(ids), "questions;", len(want), "answer entities,", len(want & set(names)), "with other names")


if __name__ == "__main__":
    main()
