"""Wikidata5M (transductive release, train + valid + test) as numpy files for gaps/kg.py. CPU, about 5 minutes.

python scripts/build_kg.py --triples wikidata5m_transductive.tar.gz --names wikidata5m_alias.tar.gz \
    --titles resources/titles.xz --out data/kg
"""
import argparse
import json
import lzma
import os
import sys
import tarfile
import time
from array import array

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.kg import FAMILY, hash64  # noqa: E402
from gaps.text import key, loose, strip_paren  # noqa: E402

FILES = ["wikidata5m_transductive_train.txt", "wikidata5m_transductive_valid.txt", "wikidata5m_transductive_test.txt"]


def read_titles(path):
    with lzma.open(path, "rb") as f:
        head = json.loads(f.readline())
        idx = np.frombuffer(f.read(2 * head["entities"]), dtype=np.uint16)
        extra = f.read().decode("utf-8").split("\n") if head["explicit"] else []
    assert len(extra) == head["explicit"] == int((idx == 65535).sum())
    return idx, extra


def ints(raw):
    """b'Q1\\tP2\\tQ3\\n...' -> array of shape (n, 3)."""
    a = np.array(raw.translate(None, b"QP").split(), dtype=np.int64)
    return a.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--triples", "--names", "--titles", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    done = os.path.join(a.out, "meta.json")
    if os.path.exists(done):
        print(f"[kg] {a.out} is ready")
        return
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    save = lambda name, x: np.save(os.path.join(a.out, name + ".npy"), x)

    # 1. entities: id, title, every name that leads to it
    pick, extra = read_titles(a.titles)
    qid, blob, off = array("q"), bytearray(), array("q", [0])
    k_hash, k_row, w_hash, w_row, x = array("Q"), array("i"), array("Q"), array("i"), 0
    with tarfile.open(a.names) as t:
        for row, line in enumerate(t.extractfile("wikidata5m_entity.txt")):
            q, *names = line.decode("utf-8").rstrip("\n").split("\t")
            if pick[row] == 65535:
                title, x = extra[x], x + 1
            else:
                title = names[pick[row]]
            qid.append(int(q[1:]))
            blob += title.encode("utf-8")
            off.append(len(blob))
            keys = set()
            for n in {title, *names}:
                k = key(n)
                keys.add("n|" + k)
                k = loose(k)
                if k:
                    keys.add("l|" + k)
            base = loose(strip_paren(title)) or loose(title)
            keys.add("b|" + base)                      # the title without '(1923 film)': who shares it
            for k in keys:
                k_hash.append(hash64(k))
                k_row.append(row)
            for w in set(loose(title).split()):
                w_hash.append(hash64(w))
                w_row.append(row)
            if (row + 1) % 1000000 == 0:
                print(f"[kg] {row + 1:,} entities ({time.time() - t0:.0f}s)", flush=True)
        rel = [l.decode("utf-8").rstrip("\n").split("\t") for l in t.extractfile("wikidata5m_relation.txt")]
    qid = np.frombuffer(qid, dtype=np.int64)
    n = len(qid)
    assert n == len(pick)
    with open(os.path.join(a.out, "titles.bin"), "wb") as f:
        f.write(blob)
    save("title_off", np.frombuffer(off, dtype=np.int64))
    for name, h, r in (("key", k_hash, k_row), ("word", w_hash, w_row)):
        h, r = np.frombuffer(h, dtype=np.uint64), np.frombuffer(r, dtype=np.int32)
        o = np.lexsort((r, h))
        save(name + "_hash", h[o])
        save(name + "_row", r[o])
    order = np.argsort(qid, kind="stable")
    save("qid", qid)
    save("qid_sorted", qid[order])
    save("qid_order", order.astype(np.int32))
    del k_hash, k_row, w_hash, w_row, blob
    print(f"[kg] {n:,} entities named ({time.time() - t0:.0f}s)", flush=True)

    # 2. relations, in the order of their names (facts are shown in this order)
    rel = sorted(((int(r[0][1:]), r[1]) for r in rel), key=lambda r: (r[1].lower(), r[0]))
    code = np.full(max(p for p, _ in rel) + 1, -1, dtype=np.int32)
    for i, (p, _) in enumerate(rel):
        code[p] = i

    # 3. facts by subject
    parts, dropped = [], 0
    with tarfile.open(a.triples) as t:
        for name in FILES:
            f = t.extractfile(name)
            tail = b""
            while True:
                c = f.read(1 << 26)
                if not c:
                    break
                c = tail + c
                cut = c.rfind(b"\n") + 1
                c, tail = c[:cut], c[cut:]
                m = ints(c)
                h = np.searchsorted(qid[order], m[:, 0])
                o = np.searchsorted(qid[order], m[:, 2])
                h, o = np.minimum(h, n - 1), np.minimum(o, n - 1)
                ok = (qid[order][h] == m[:, 0]) & (qid[order][o] == m[:, 2]) & (m[:, 1] < len(code))
                ok &= code[np.minimum(m[:, 1], len(code) - 1)] >= 0
                dropped += int((~ok).sum())
                parts.append(np.stack([order[h[ok]], code[m[ok, 1]], order[o[ok]]], 1).astype(np.int32))
            if tail.strip():
                raise SystemExit(f"[kg] {name}: cut off")
    m = np.concatenate(parts)
    del parts
    m = m[np.lexsort((m[:, 2], m[:, 1], m[:, 0]))]
    keep = np.ones(len(m), bool)
    keep[1:] = (m[1:] != m[:-1]).any(1)
    m = m[keep]
    save("fact_off", np.searchsorted(m[:, 0], np.arange(n + 1)).astype(np.int64))
    save("fact_rel", m[:, 1].astype(np.int16))
    save("fact_obj", m[:, 2])

    # 4. family facts by object, so that "D | child | X" is seen from X too
    fam = [i for i, (_, l) in enumerate(rel) if l in FAMILY]
    assert len(fam) == len(FAMILY)
    v = m[np.isin(m[:, 1], fam)]
    v = v[np.lexsort((v[:, 0], v[:, 1], v[:, 2]))]
    save("back_off", np.searchsorted(v[:, 2], np.arange(n + 1)).astype(np.int64))
    save("back_rel", v[:, 1].astype(np.int16))
    save("back_sub", v[:, 0])
    meta = {"entities": n, "facts": len(m), "dropped": dropped, "relations": rel, "with_facts": int((np.diff(
        np.searchsorted(m[:, 0], np.arange(n + 1))) > 0).sum())}
    with open(done + ".part", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(done + ".part", done)
    print(f"[kg] {len(m):,} facts, {len(rel)} relations, {dropped} dropped -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
