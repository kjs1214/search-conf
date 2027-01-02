"""Passages that state the KB's facts wrongly (both.sh): what wrong.sh does to the KB, done to the text, and everywhere in the corpus.

Every fact of the KB has a fixed number in [0, 1) and a wrong object, made as those of wrong.sh are (gaps/kg.py, Wrong: the object of another fact
with the same relation), but with a seed of their own. So which facts the text has wrong says nothing about which ones the KB has wrong, and where
both are wrong they name different objects but for chance. When the number is below the share, the page of the fact's subject gives the wrong
object: wherever a passage of that page names the right one, by any name the KB knows for it or by the adjective of a country ("American"), the
wrong one stands there. The names of the page's own subject are left alone. A page that names the object in no such way stays as it is, and so do
the pages of others, where the fact may stand, too.

The errors do not know the questions: the facts on which the council tests its witnesses meet them as often as those the questions need. Nothing of
the index changes: a passage comes up for the same searches as before and only says something else. Dates and numbers are no objects of the KB and
stay right. So does what kind of thing the subject is and how it is called (gaps/council.py, EMPTY): with these exchanged a page reads as broken and not
as wrong ("a feature human"). The council's test does not ask for them either, and of the questions 1.6 % of SimpleQuestions do (the kind).
"""
from __future__ import annotations

import re
import threading

import numpy as np

from .council import EMPTY
from .demonyms import DEMONYMS
from .kg import KG, Wrong
from .text import key, loose, strip_paren

LONGEST = 8              # words of a name that is looked for in a passage
_WORD = re.compile(r"[^\W_]+")
_LANGUAGE = " language"
_ARTICLE = re.compile(r"(?<![^\W_])([Aa])n?(\s+)$")
_LIKE_YOU = ("uni", "uk", "uga", "uru", "usa", "us ", "eu", "one ", "ewe")          # "a Ukrainian"


def _bare(title: str) -> str:
    return strip_paren(title) or title


def _article(before: str, name: str) -> str:
    """The text before a name that is put in, with the article the name needs: "an Italian" and "a Spanish", not "an Spanish"."""
    vowel = name[:1].lower() in "aeiou" and not (name.lower() + " ").startswith(_LIKE_YOU)
    return _ARTICLE.sub(lambda m: m.group(1) + ("n" if vowel else "") + m.group(2), before) if name else before


class _Docs:
    def __init__(self, docs, fix):
        self.docs, self.fix = docs, fix

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, i):
        return self.fix(self.docs[i])


class Misstated:
    """A search that returns what the search under it returns, with the passages as they are in this world. kg: the KB as it is."""

    def __init__(self, search, kg: KG, share: float, seed: int):
        self.base, self.kg, self.share, self.seed = search, kg, share, seed
        self.says = Wrong(kg, share, seed).fact_obj                    # the object the text gives for each fact of the KB
        kept = np.isin(kg.fact_rel, [kg.rel_code[r] for r in EMPTY if r in kg.rel_code])
        self.says = np.where(kept, kg.fact_obj, self.says)
        self.wrong = int((self.says != kg.fact_obj).sum())
        self.docs = _Docs(search.docs, self.fix)
        self.lock, self.made, self.seen, self.changed = threading.Lock(), {}, 0, 0

    def __getattr__(self, name):                                       # MAX_N, top_ids, stats: those of the search under it
        return getattr(self.__dict__["base"], name)

    def search(self, query: str, k: int = 3) -> list[dict]:
        return [self.fix(d) for d in self.base.search(query, k=k)]

    # ---- the page
    def subject(self, title: str) -> int | None:
        """The entity whose page this is: the only one with this title."""
        k = key(title)
        rows = [r for r in self.kg.named("n", k) if key(self.kg.title(r)) == k] if k else []
        return rows[0] if len(rows) == 1 else None

    def errors(self, row: int) -> dict[int, int]:
        """{right object: wrong one} of the facts of this entity that the text has wrong. An object under two relations has one wrong one."""
        a, b, out = int(self.kg.fact_off[row]), int(self.kg.fact_off[row + 1]), {}
        for o, w in zip(self.kg.fact_obj[a:b], self.says[a:b]):
            if o != w and int(o) != row:
                out.setdefault(int(o), int(w))
        return out

    def fix(self, d: dict) -> dict:
        """The passage as it is in this world: the same object every time it is asked for."""
        with self.lock:
            if d["id"] in self.made:
                return self.made[d["id"]]
        row = self.subject(d["title"])
        todo = self.errors(row) if row is not None else {}
        text = restate(self.kg, d["text"], row, todo) if todo else d["text"]
        out = d if text == d["text"] else dict(d, text=text)
        with self.lock:
            if d["id"] not in self.made:
                self.made[d["id"]] = out
                self.seen, self.changed = self.seen + 1, self.changed + (out is not d)
            return self.made[d["id"]]


def restate(kg: KG, text: str, row: int, todo: dict[int, int]) -> str:
    """The text with the wrong object wherever it names the right one. todo: {right object: wrong one}."""
    words = [(m.start(), m.end(), loose(m.group())) for m in _WORD.finditer(text)]
    adjectives = {}
    for o, w in todo.items():
        for a in DEMONYMS.get(kg.title(o), ()):
            adjectives.setdefault(loose(a), DEMONYMS.get(kg.title(w), [_bare(kg.title(w))])[0])
    out, at, i = [], 0, 0
    while i < len(words):
        new, last = None, None
        for n in range(min(LONGEST, len(words) - i), 0, -1):           # the longest name that begins here
            start, end = words[i][0], words[i + n - 1][1]
            there, k = text[start:end], " ".join(x[2] for x in words[i:i + n])
            letters = sum(map(len, k.split()))
            if "\n" in there or not k or letters < 2 or (letters < 4 and not there.isupper()):        # "In" is no name of India, "US" is one
                continue
            rows = kg.named("l", k)
            if row in rows:                                            # the page's own subject
                last = i + n
                break
            hit = next((o for o in todo if o in rows), None)
            if hit is not None:
                new, last = _bare(kg.title(todo[hit])), i + n
                if new.endswith(_LANGUAGE) and not k.endswith("language"):
                    new = new[:-len(_LANGUAGE)]
            elif k in adjectives and there[:1].isupper():
                new, last = adjectives[k], i + n
            if last is not None:
                if there.islower():
                    new = new.lower()
                break
        if last is None:
            i += 1
            continue
        if new is not None:
            out += [_article(text[at:words[i][0]], new), new]
            at = words[last - 1][1]
        i = last
    return "".join(out) + text[at:]
