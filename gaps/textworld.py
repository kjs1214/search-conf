"""Passages that are gone, or that state a fact wrongly (text.sh): what drop.sh and wrong.sh do to the KB, done to the text.

lost    A share of the corpus's titles is gone. A title has a fixed number in [0, 1) (a hash of the title and the seed), and every
        passage of the title is gone when the number is below the share: a search never returns it and the next passages move up.
        What is gone at 20 % is gone at 40 %.
stated  A share of the passages that state a fact of a question state it wrongly. The value of the fact (the bridge for the first
        fact, the answer for the second) is replaced, wherever it stands in a passage of that title, by the value another question
        has in the same place (scripts/text_facts.py): a wrong place of birth is the place of birth of somebody else. A fact has a
        fixed number (a hash of its passage's title, its place in the chain and the seed), so what is wrong at 20 % is wrong, in
        the same way, at 40 %. The index is not touched: the passage comes up for the same searches as before and only says
        something else. No other passage is changed, so another one may still state the fact rightly.
The KB is as it is in both worlds.
"""
from __future__ import annotations

import hashlib
import re

from .text import MONTH_NAMES, key, parse_date, strip_paren

LOST_DEPTH = 8           # a search for k passages first takes k * LOST_DEPTH + 8 from the index, and more when too many are gone


def unit(what: str, seed: int) -> float:
    """A fixed number in [0, 1) for a string."""
    return int.from_bytes(hashlib.blake2b(f"{seed}|{what}".encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little") / 2 ** 64


def lost_number(title: str, seed: int) -> float:
    return unit("lost|" + key(title), seed)


def stated_number(title: str, place: int, seed: int) -> float:
    return unit(f"stated|{key(title)}|{place}", seed)


class Lost:
    """A search without the passages of the titles that are gone: the next ones move up, as if they had never been there."""

    def __init__(self, search, share: float, seed: int = 1):
        self.base, self.docs, self.share, self.seed = search, search.docs, share, seed
        self._away: dict[int, bool] = {}

    def away(self, i: int) -> bool:
        if i not in self._away:
            self._away[i] = lost_number(self.docs[i]["title"], self.seed) < self.share
        return self._away[i]

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not query or not query.strip():
            return []
        n = k * LOST_DEPTH + 8
        while True:
            ids = self.base.top_ids(query, n)
            out = [i for i in ids if not self.away(i)][:k]
            if len(out) >= k or n >= self.base.MAX_N or len(ids) < n:
                return [self.docs[i] for i in out]
            n = min(n * 4, self.base.MAX_N)


def written(*names) -> list[str]:
    """The ways a value may be written in a passage, as they are written, longest first: its names, each also without what
    stands in parentheses at its end, and a date in its usual forms."""
    out = set()
    for n in names:
        n = " ".join(str(n or "").split())
        if not n:
            continue
        out |= {n, strip_paren(n)}
        d = parse_date(n)
        if d and d[1] in MONTH_NAMES:
            y, mo, da = d
            mn = MONTH_NAMES[mo].capitalize()
            out |= {f"{da} {mn} {y}", f"{mn} {da}, {y}", f"{mn} {da} {y}", f"{mn} {da},{y}"}
    return sorted((o for o in out if len(o) >= 2), key=lambda s: (-len(s), s))


def pattern(names) -> re.Pattern:
    """Any of the names as a whole word or run of words, whatever the case and the spacing."""
    return re.compile(r"(?<!\w)(?:" + "|".join(r"\s+".join(map(re.escape, n.split())) for n in names) + r")(?!\w)", re.I)


def restate(text: str, names, new: str) -> str:
    """The text with every one of the names replaced by the new value."""
    return pattern(names).sub(lambda m: new, text) if names else text


def swaps(plan: dict, share: float) -> dict:
    """What is replaced in the passages of which title, for one question at one level. plan: the question's entry in the file
    scripts/text_facts.py writes ({"1": {...}, "2": {...}}); a fact is stated wrongly when it can be (ok) and its number is below
    the share."""
    out: dict[str, list] = {}
    for f in plan.values():
        if f.get("ok") and f["u"] < share:
            out.setdefault(key(f["title"]), []).append((f["names"], f["new"]))
    return out


class _Docs:
    def __init__(self, docs, fix):
        self.docs, self.fix = docs, fix

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, i):
        return self.fix(self.docs[i])


class Stated:
    """The search of one episode in which the passages of some titles state a fact of the question wrongly (swaps)."""

    def __init__(self, search, todo: dict):
        self.base, self.todo = search, todo
        self.docs = _Docs(search.docs, self.fix) if todo else search.docs

    def fix(self, d: dict) -> dict:
        todo = self.todo.get(key(d["title"]))
        if not todo:
            return d
        text = d["text"]
        for names, new in todo:
            text = restate(text, names, new)
        return dict(d, text=text)

    def search(self, query: str, k: int = 3) -> list[dict]:
        found = self.base.search(query, k=k)
        return [self.fix(d) for d in found] if self.todo else found
