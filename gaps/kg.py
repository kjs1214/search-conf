"""The knowledge base: Wikidata5M, read from the files scripts/build_kg.py wrote, and the agent's one tool on it.

An entity is a Wikidata id. It is shown by one title ("The Silent Partner (1917 film)"); its other names only lead to
it. No two things are ever merged because they share a name, and a name that leads nowhere is never answered with
another entity's facts: the names that come close are listed and the agent has to ask for one of them.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re

import numpy as np

from .text import key, loose, strip_paren

# relations Wikidata states from either side: a parent's "child" is the child's "father" or "mother"
FAMILY = {"father": ("child",), "mother": ("child",), "child": ("father", "mother"), "spouse": ("spouse",),
          "sibling": ("sibling",)}
SEP = " | "
MAX_FACTS = 150          # facts shown of one entity
MAX_ENTRIES = 3          # entities shown for one name
MAX_NAMES = 10           # names listed when none is exactly the one asked for


def hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


class KG:
    def __init__(self, path: str):
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.relations = [r[1] for r in self.meta["relations"]]
        self.rel_code = {r: i for i, r in enumerate(self.relations)}
        for name in ("title_off", "key_hash", "key_row", "word_hash", "word_row", "qid", "qid_sorted", "qid_order",
                     "fact_off", "fact_rel", "fact_obj", "back_off", "back_rel", "back_sub"):
            setattr(self, name, np.load(os.path.join(path, name + ".npy")))
        with open(os.path.join(path, "titles.bin"), "rb") as f:
            self._b = f.read()                       # everything is in memory (about 1 GB): lookups take under 1 ms

    # ---- entities
    def title(self, row: int) -> str:
        return self._b[int(self.title_off[row]):int(self.title_off[row + 1])].decode("utf-8")

    def id(self, row: int) -> str:
        return f"Q{int(self.qid[row])}"

    def row(self, qid: str) -> int:
        """Row of a Wikidata id, -1 if the KB does not have it."""
        q = int(qid[1:])
        i = int(np.searchsorted(self.qid_sorted, q))
        return int(self.qid_order[i]) if i < len(self.qid_sorted) and self.qid_sorted[i] == q else -1

    @staticmethod
    def _rows(hashes, rows, k: str, limit: int | None = None) -> list[int]:
        h = np.uint64(hash64(k))
        a, b = np.searchsorted(hashes, h, "left"), np.searchsorted(hashes, h, "right")
        if limit is not None:
            b = min(b, a + limit)
        return [int(r) for r in rows[a:b]]

    def named(self, kind: str, k: str) -> list[int]:
        """kind n: a name as written (case aside); l: also accents and punctuation aside; b: titles whose part before
        the parentheses is k."""
        return self._rows(self.key_hash, self.key_row, f"{kind}|{k}")

    def n_facts(self, row: int) -> int:
        return int(self.fact_off[row + 1] - self.fact_off[row])

    def find(self, name: str):
        """('exact', rows) the entities with this name; ('near', rows) entities whose name is this one up to what
        stands in parentheses; ('none', [])."""
        name = (name or "").strip().strip('"').strip()
        if re.fullmatch(r"Q\d+", name):
            r = self.row(name)
            if r >= 0:
                return "exact", [r]
        for kind, f in (("n", key), ("l", loose)):
            k = f(name)
            rows = self.named(kind, k) if k else []
            if rows:                                      # its own title goes before a name that only leads to it
                own = [r for r in rows if f(self.title(r)) == k]
                return "exact", own or rows
        base = loose(strip_paren(name))
        rows = (self.named("l", base) + self.named("b", base)) if base else []
        return ("near", list(dict.fromkeys(rows))) if rows else ("none", [])

    def close_names(self, name: str, n: int = 3) -> list[str]:
        """Titles spelled almost like the name (at least one word in common), best first."""
        q = loose(name)
        posts = sorted((self._rows(self.word_hash, self.word_row, w, 2001) for w in set(q.split())), key=len)
        cand: dict[str, str] = {}
        for rows in posts:
            for r in rows[:2000]:
                t = self.title(r)
                cand.setdefault(loose(t), t)
            if len(cand) >= 4000:
                break
        return [cand[k] for k in difflib.get_close_matches(q, list(cand), n=n, cutoff=0.75)]

    # ---- facts
    def facts(self, row: int) -> list[tuple[str, str, int]]:
        """[(subject title, relation, object title)] with the entity as subject, then family facts stated only from
        the other side ("D | child | X" when the KB has no father or mother of X who is D)."""
        t = self.title(row)
        a, b = int(self.fact_off[row]), int(self.fact_off[row + 1])
        rel, obj = self.fact_rel[a:b], self.fact_obj[a:b]
        out = [(t, self.relations[int(r)], self.title(int(o))) for r, o in zip(rel, obj)]
        have = {(self.relations[int(r)], int(o)) for r, o in zip(rel, obj)}
        a, b = int(self.back_off[row]), int(self.back_off[row + 1])
        for r, s in zip(self.back_rel[a:b], self.back_sub[a:b]):
            r, s = self.relations[int(r)], int(s)
            if not any((x, s) in have for x in FAMILY[r]):
                out.append((self.title(s), r, t))
        return out

    def has(self, s: int, relation: str, o: int) -> bool:
        """Is the fact in the KB, from either side for family relations?"""
        def one(x, r, y):
            a, b = int(self.fact_off[x]), int(self.fact_off[x + 1])
            return bool(((self.fact_rel[a:b] == self.rel_code[r]) & (self.fact_obj[a:b] == y)).any())
        return one(s, relation, o) or any(one(o, r, s) for r in FAMILY.get(relation, ()))

    def objects(self, s: int, relation: str) -> list[int]:
        a, b = int(self.fact_off[s]), int(self.fact_off[s + 1])
        return [int(o) for o in self.fact_obj[a:b][self.fact_rel[a:b] == self.rel_code[relation]]]


class View:
    """The KB one episode sees: Wikidata5M, plus `added` facts in the filled-KB condition.
    added: [{"id": subject id, "row": its row or -1, "title": its title, "names": [...], "relation": r,
             "object": object title}]"""

    def __init__(self, kg: KG, added=()):
        self.kg, self.added = kg, list(added)

    def _added(self, name: str, rows) -> list[dict]:
        k = {loose(name)}
        return [f for f in self.added if (f["row"] >= 0 and f["row"] in rows) or
                (f["row"] < 0 and k & {loose(n) for n in [f["title"], *f["names"]]})]

    def lookup(self, name: str):
        """(what the agent reads, record)."""
        kg = self.kg
        how, rows = kg.find(name)
        new = self._added(name, rows if how == "exact" else ())
        if any(f["row"] < 0 for f in new):               # an entity only the added facts know
            how, rows = "exact", []
        rec = {"name": name, "how": how, "ids": [kg.id(r) for r in rows[:MAX_NAMES]]}
        if new:
            rec["added"] = len(new)
            rec["ids"] = list(dict.fromkeys(rec["ids"] + [f["id"] for f in new]))
        if how == "exact":
            blocks = []
            for r in rows[:MAX_ENTRIES]:
                t = kg.title(r)
                note = "" if loose(t) == loose(name) or name.strip() == kg.id(r) else \
                    f'("{name}" is listed as another name of {t}.)\n'
                blocks.append(note + self.entry(r, [f for f in new if f["row"] == r]))
            lines = [SEP.join((f["title"], f["relation"], f["object"])) for f in new if f["row"] < 0]
            if lines:
                blocks.append("\n".join(lines))
            shown = set(rows[:MAX_ENTRIES])
            others = [r for r in kg.named("b", loose(strip_paren(name))) if r not in shown] \
                if strip_paren(name) == name.strip() else []
            if len(rows) > MAX_ENTRIES or others:
                blocks.append(self._names("Other entities with this name: ", rows[MAX_ENTRIES:] + others))
            return "\n\n".join(blocks), rec
        head = f'No entity named "{name}" in the KB.'
        if how == "near":
            return head + "\n" + self._names("Entities with a similar name: ", rows, name), rec
        close = kg.close_names(name)
        rec["close"] = close
        return head + (" Similar names: " + "; ".join(close) if close else ""), rec

    def _names(self, head: str, rows, near: str | None = None) -> str:
        kg, rows = self.kg, list(dict.fromkeys(rows))
        if near is None:
            rows.sort(key=lambda r: (-kg.n_facts(r), r))
        else:
            q = loose(near)
            rows.sort(key=lambda r: (-difflib.SequenceMatcher(None, q, loose(kg.title(r))).ratio(), r))
        more = f"; and {len(rows) - MAX_NAMES} more" if len(rows) > MAX_NAMES else ""
        return head + "; ".join(kg.title(r) for r in rows[:MAX_NAMES]) + more

    def entry(self, row: int, added) -> str:
        """All facts about the entity in the order of their relations; an added fact stands where it would stand if the
        KB had it, so nothing marks it."""
        t = self.kg.title(row)
        facts = sorted([*self.kg.facts(row), *((t, f["relation"], f["object"]) for f in added)],
                       key=lambda f: f[1].lower())
        lines = [SEP.join(f) for f in facts[:MAX_FACTS]]
        if len(facts) > MAX_FACTS:
            lines.append(f"... and {len(facts) - MAX_FACTS} more facts")
        return "\n".join(lines) if lines else f'"{t}" is in the KB but has no facts.'


def unit(n: int, seed: int) -> np.ndarray:
    """A fixed number in [0, 1) for each of n facts, the same on every machine and with every numpy: splitmix64 of the fact's
    place in the KB's files and the seed."""
    x = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed * 0xD1B54A32D192ED03 % 2 ** 64)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class Thin(KG):
    """The KB without a share of its facts (drop.sh). Every fact has a fixed number in [0, 1) and is gone when the number is
    below the share, so what is deleted at 20 % is also deleted at 40 %. Entities and their names stay. A family fact goes
    from both sides at once, as it is one fact; its counterpart ("father" for "child") is another fact with its own number."""

    def __init__(self, kg: KG, share: float, seed: int = 1):
        self.__dict__.update(kg.__dict__)
        keep = unit(len(kg.fact_rel), seed) >= share
        self.share, self.deleted = share, int(len(keep) - keep.sum())
        left = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
        self.fact_off, self.fact_rel, self.fact_obj = left[kg.fact_off], kg.fact_rel[keep], kg.fact_obj[keep]
        # the family facts by object are a second list of the same facts: where each of them stands in the first
        fam = np.flatnonzero(np.isin(kg.fact_rel, [kg.rel_code[r] for r in FAMILY]))
        subject = np.repeat(np.arange(len(kg.fact_off) - 1, dtype=np.int32), np.diff(kg.fact_off))[fam]
        order = np.lexsort((subject, kg.fact_rel[fam], kg.fact_obj[fam]))
        if not (np.array_equal(subject[order], kg.back_sub) and np.array_equal(kg.fact_rel[fam][order], kg.back_rel)):
            raise ValueError("the KB's two lists of family facts do not match")
        keep = keep[fam[order]]
        left = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
        self.back_off, self.back_rel, self.back_sub = left[kg.back_off], kg.back_rel[keep], kg.back_sub[keep]


WRONG_STREAM = 1_000_003     # the numbers that decide which facts are wrong are not those that decide which are deleted
WRONG_TRIES = 8


def other_objects(kg: KG, seed: int) -> np.ndarray:
    """For every fact the object it has when it is stated wrongly: the object of another fact with the same relation, at a
    place fixed by the fact's own place and the seed, never its own object. So a wrong "place of birth" is a place of birth
    of somebody else, and often-named objects are often the wrong one. A fact keeps its object when no other object stands
    under its relation (after WRONG_TRIES draws)."""
    n = len(kg.fact_rel)
    order = np.argsort(kg.fact_rel, kind="stable")           # the facts relation by relation, in the order of the files
    rel, obj = kg.fact_rel[order], kg.fact_obj[order]
    start = np.searchsorted(rel, rel, "left")
    size = np.searchsorted(rel, rel, "right") - start
    new = kg.fact_obj.copy()
    todo = np.flatnonzero(size > 1)
    for t in range(WRONG_TRIES):
        if not len(todo):
            break
        u = unit(n, seed + WRONG_STREAM * (t + 2))[order[todo]]
        step = 1 + np.minimum((u * (size[todo] - 1)).astype(np.int64), size[todo] - 2)        # 1 .. size - 1: another place
        got = obj[start[todo] + (todo - start[todo] + step) % size[todo]]
        ok = got != obj[todo]
        new[order[todo[ok]]] = got[ok]
        todo = todo[~ok]
    return new


class Wrong(KG):
    """The KB with a share of its facts stated wrongly (wrong.sh). Every fact has a fixed number in [0, 1), another one than
    Thin's, and when the number is below the share the fact keeps its subject and relation and has another object
    (other_objects). What is wrong at 20 % is wrong in the same way at 40 %. Nothing is deleted and nothing is added; entities
    and their names stay. A family fact is one fact, so it moves on both sides at once ("X | father | D" becomes
    "X | father | E" in the entry of X, and E's entry names X); its counterpart ("D | child | X") is another fact with its own
    number, so an entry can show a wrong father next to the right one stated from the other side."""

    def __init__(self, kg: KG, share: float, seed: int = 1):
        self.__dict__.update(kg.__dict__)
        n = len(kg.fact_rel)
        new = other_objects(kg, seed)
        hit = (unit(n, seed + WRONG_STREAM) < share) & (new != kg.fact_obj)
        self.share, self.wrong = share, int(hit.sum())
        self.fact_obj = np.where(hit, new, kg.fact_obj).astype(kg.fact_obj.dtype)
        # the family facts by object: the same facts once more, with the objects they have now
        fam = np.flatnonzero(np.isin(kg.fact_rel, [kg.rel_code[r] for r in FAMILY]))
        subject = (np.searchsorted(kg.fact_off, fam, "right") - 1).astype(kg.back_sub.dtype)
        rel, obj = kg.fact_rel[fam], self.fact_obj[fam]
        order = np.lexsort((subject, rel, obj))
        self.back_rel, self.back_sub = rel[order], subject[order]
        self.back_off = np.searchsorted(obj[order], np.arange(len(kg.fact_off))).astype(kg.back_off.dtype)
