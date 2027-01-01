"""The council, second version (council2.sh): one rule for a fact the KB states wrongly and for one the KB does not have. As in
gaps/council.py three witnesses are heard under the KB's tool, each alone: the KB (K), a reader of the passages (T) and the model
without a source (M). What is new:

  a gap is filled      when no relation of the entry gives what the agent asked for, or the KB has no such entity, the object the passages
                       give is put there as a fact. The first version did nothing in these places
  a second look        when the first passages do not say it, the reader gets the entity's own page and the next ones of the same search
  both sides are heard when the passages name another object than the KB, a search is made for the KB's object too, and the reader is asked
                       which of the two the passages bear out. It is not told who said which. So it can stand by its word, take it back, or
                       say that both are right
  the likelier object  is shown: no object is hidden any more. An object stands as a fact when it is more likely right than not
  it says so           when none is, no object stands as a fact: a line says that this is not certain and what the sources name, the likeliest
                       first. And when no source says what was asked for, a line says that. Whoever reads the entry may then say that he does
                       not know. The first version left or hid the KB's object without a word
  object by object     of several objects under a relation the passages can bear out one and not the others
  worth by kind        how much the KB and the passages are worth is kept for each relation, how much the model is worth for well-known and
                       for little-known entities; a kind with few keys is pulled towards the witness's overall worth

Worth is found out as before: before the first question, on facts of the KB picked at random, without an answer key. Where two witnesses
agree they are the key for the third. No question, no reference answer and no list of wrong facts is read here.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .council import (AUDIT, FEW, KNOW, OPEN, READ, UNTRIED, WHERE, Council, alike, pointed, values, visible, weigh)
from .io import append, read_jsonl
from .kg import MAX_FACTS, SEP, View
from .text import key, loose, parse_date, strip_paren

VERSION = "council2"
EVEN = 0.5                   # an object is shown from here
DEEP = 10                    # passages one search brings; the reader sees the first of them, and in the second look the others
OWN = 4                      # passages of the entity's own page in the second look
SECOND = 8                   # passages of the second look
PASSAGE, PAGE = 2000, 1200   # characters of a passage in the first look; in the second one and when both sides are heard
PULL = 10                    # the worth of a kind is that of its keys and of so many keys at the witness's overall worth
EACH = 8                     # objects of one relation that are told apart
LABEL = 8                    # a request of more words than this is no relation a gap can be filled under
NOT_SURE, ANOTHER, NOT_KNOWN = "(not certain: {relation}. The sources disagree; one of them says {one}", ", another {two}", "(not known: {fact}. No source says it)"
VAGUE = {"", "information", "info", "details", "facts", "fact", "overview", "biography", "background", "description", "identity", "entity",
         "about", "all", "general", "general information", "summary", "everything", "profile", "data", "properties", "relations", "name"}

TIME = re.compile(r"\b(date|dates|year|years|when|time|day|month|century|age|period|era|born|died|birth|death|since|until|start|end)\b")       # a request
PLACE = re.compile(r"\b(place|where|country|city|location)\b")                                        # ... that a date can answer, unless it asks for a place

ITSELF = """An entry of a knowledge base has these relations: {relations}
Somebody needs the "{fact}" of the entity. Which relation is the "{fact}" itself, under the same or another name? Reply with the name of that one relation alone, as written above, and no sentence. If none of them is the "{fact}" itself (only something related to it, or a first step towards it), reply: none"""
HEAR = """Passages:
{passages}

Two people complete the triple {title} | {relation} | ? in different ways.
A: {a}
B: {b}
Which one do the passages bear out for {title}? Reply with one word: A, B, both, or neither (when they say neither of it about {title})."""

WAYS = {"2d": {}, "2dn": {"fill": False}, "2df": {"fix": False}, "2dh": {"hear": False}, "2d1": {"looks": 1}, "2dk": {"kinds": False},
        "2dq": {"say": False}, "2dx": {"put": False, "fill": False}}
STANDARD = dict(fix=True, put=True, fill=True, hear=True, looks=2, kinds=True, say=True)


def is_date(name: str) -> bool:
    return bool(parse_date(name) or re.fullmatch(r"(?:(?:c|ca|circa|about|in) )?(?:[a-z]+ )?\d{3,4}(?: (?:ad|bc|bce|ce))?", loose(name)))


def asks_for_time(fact: str) -> bool:
    return bool(TIME.search(loose(fact))) and not PLACE.search(loose(fact))


def way_of(name: str) -> dict:
    """2d the whole; 2dx takes out what is wrong and puts nothing in, here or in a gap; 2dn corrects and leaves gaps as they are; 2df fills gaps and leaves the KB's facts as they are; 2dh takes the reader's first word
    (both sides are not heard); 2d1 no second look; 2dk one worth for each witness, whatever the kind of fact; 2dq does not say when a fact
    is not certain and shows the likeliest object."""
    return dict(STANDARD, **WAYS[name])


def not_sure(relation: str, named: list[list[str]]) -> str:
    """The line for a fact nobody can settle; named: what each source names, the likeliest first."""
    one, *two = ["; ".join(x[:3]) for x in named if x]
    return NOT_SURE.format(relation=relation, one=one) + (ANOTHER.format(two=two[0]) if two else "") + ")"


def text_of(d: dict, n: int) -> str:
    return f"{d['title']}. {d['text']}"[:n]


def shown(docs: list[dict], n: int) -> str:
    return "\n\n".join(f"[{i}] {text_of(d, n)}" for i, d in enumerate(docs, 1))


def first_word(reply: str) -> str:
    return (loose(reply).split() or [""])[0]


def stands(rec: dict, way: dict) -> tuple[list, bool | None, bool | None, str | None]:
    """What the reader says in the end: (its names, do they agree with the KB's, with the model's, how the hearing ended)."""
    if not rec["said"] or rec["look"] > way["looks"]:
        return [], None, None, None
    if rec["kt"] or not way["hear"] or rec["ruling"] in (None, "t"):
        return rec["said"], rec["kt"], rec["tm"], None
    if rec["ruling"] == "none" and not rec["tm"]:                # it takes its word back; not when the model, which has seen no passage, named the same
        return [], None, None, "none"
    if rec["ruling"] == "k":                                     # it goes over to the KB's object
        return rec["said"], True, rec["km"], "k"
    return rec["said"], False, rec["tm"], "both" if rec["ruling"] == "both" else None


def count(recs: list[dict], way: dict, edges: list[float]) -> dict:
    """Where two witnesses agree they are the key for the third: {witness: {kind: [right, keys]}}."""
    held: dict[str, dict] = {"K": {}, "T": {}, "M": {}}

    def add(w, kind, right):
        x = held[w].setdefault(kind, [0, 0])
        x[0], x[1] = x[0] + bool(right), x[1] + 1
    for r in recs:
        said, kt, tm, end = stands(r, way)
        kt = kt or end == "both"                                 # the passages bear the KB's object out, too
        if said and tm:
            add("K", r["relation"], kt or r["km"])
        if said and r["km"]:
            add("T", r["relation"], kt or tm)
        if said and kt and r["known"]:
            add("M", fame_of(r, edges), r["km"] or tm)
    return held


def fame_of(rec: dict, edges: list[float]) -> str:
    return str(sum(rec["fame"] > e for e in edges))


def overall(kinds: dict) -> tuple[float, int]:
    right, n = (sum(x[i] for x in kinds.values()) for i in (0, 1))
    return (min(max((right + 1) / (n + 2), 0.02), 0.98) if n >= FEW else UNTRIED), n


def worth(held: dict, rec: dict, way: dict, edges: list[float]) -> dict:
    """{"K": ..., "T": ..., "M": ...} for this kind of fact."""
    out = {}
    for w, kind in (("K", rec["relation"]), ("T", rec["relation"]), ("M", fame_of(rec, edges))):
        p, _ = overall(held[w])
        right, n = held[w].get(kind, (0, 0)) if way["kinds"] else (0, 0)
        out[w] = min(max((right + PULL * p) / (n + PULL), 0.02), 0.98)
    return out


def settle(rec: dict, trust: dict, way: dict) -> tuple[str, list | None, float, float]:
    """What becomes of the KB's objects: (kept | trimmed | replaced | both | open, which of them stay when not all do, the probability that
    the KB's object is right, that the passages' is). open: neither is more likely right than not."""
    said, kt, tm, end = stands(rec, way)
    if not way["fix"]:
        return "kept", None, trust["K"], 0.0
    if kt:
        each = rec["each"]
        if each and any(each) and not all(each):                 # several objects, and the passages have only some of them
            k = weigh(trust, rec["mu"], "other", None, rec["pk"], rec["pt"])[0]
            if k < EVEN:
                return "trimmed", [i for i, ok in zip(rec["kb"], each) if ok] + rec["kb"][len(each):], 1.0, 1.0
        return "kept", None, 1.0, 1.0
    model = None if not rec["known"] else "k" if rec["km"] else "t" if said and tm else "other"
    if not said:                                                 # nothing speaks for another object that could be shown
        k = weigh(trust, rec["mu"], None, model, rec["pk"], rec["pt"])[0]
        return ("open" if way["say"] and k < EVEN else "kept"), None, k, 0.0
    back = 0.0
    if rec["back"]:                                              # a parent who names the child may be the father or the mother
        back = trust["K"] * (0.5 if rec["relation"] in ("father", "mother") else 1)
    k, t = weigh(trust, rec["mu"], "other", model, rec["pk"], rec["pt"], back)
    ours, theirs = k >= EVEN or end == "both", t >= EVEN
    if not ours and not theirs:
        if way["say"]:
            return "open", None, k, t
        ours, theirs = k > t, t >= k
    return ("both" if ours and theirs else "replaced" if theirs else "kept"), None, k, t


class Council2(Council):
    """The witnesses of one KB, one corpus and one model. folder/checks.jsonl: what they said about a fact of the KB; folder/gaps.jsonl:
    what the passages say about something the KB does not have. Everything is asked once."""

    def __init__(self, kg, search, helper, folder, topk: int = 3, audit: int = AUDIT, seed: int = 1, workers: int = 32):
        n = len(kg.fact_off) - 1
        self.names_it = np.bincount(kg.fact_obj, minlength=n) + np.diff(kg.fact_off)       # facts of the KB with this entity on either side
        self.gap_path = os.path.join(folder, "gaps.jsonl")
        self.gaps = {(r["at"], r["ask"]): r for r in read_jsonl(self.gap_path)}
        self.pages, self.same_thing, self.held = {}, {}, {}
        super().__init__(kg, search, helper, folder, topk, audit, seed, workers)

    # ---- the reader of the passages
    def look(self, title: str, relation: str, docs: list[dict], several: bool, size: int, dates: bool = False) -> tuple[list[str], str, list[str]]:
        """(the names the passages give, the reply, the words it pointed to). dates: may the object be a date? The KB's never are."""
        if not docs:
            return [], "", []
        text, ask = shown(docs, size), dict(title=title, relation=relation)
        reply = self.helper.ask(READ.format(passages=text, **ask))
        said, words = [], []
        for v in values(reply, title, several):
            if is_date(v) and not dates:
                continue
            if not visible(v, text):                             # read off other words ("Indian"), or not read there at all
                words.append(self.helper.ask(WHERE.format(passages=text, value=v, **ask)))
                if not pointed(words[-1], title, text):
                    continue
            said.append(v)
        return said, reply, words

    def page(self, title: str) -> list[dict]:
        """Passages of the entity's own page, as far as a search for its name brings them."""
        if title not in self.pages:
            whole, bare, docs = key(title), loose(strip_paren(title)), self.search.search(title, k=DEEP)
            self.pages[title] = ([d for d in docs if key(d["title"]) == whole] or
                                 [d for d in docs if bare and loose(strip_paren(d["title"])) == bare])[:OWN]
        return self.pages[title]

    def read(self, title: str, relation: str, docs: list[dict], several: bool, dates: bool = False) -> dict:
        """First the best passages; when they do not say it, the entity's own page and the next ones."""
        first = docs[:self.topk]
        said, reply, words = self.look(title, relation, first, several, PASSAGE, dates)
        out = {"said": said, "look": 1, "from": first, "T": [reply], "words": words}
        if not said:
            had = {d["id"] for d in first}
            more = list({d["id"]: d for d in [*self.page(title), *docs[self.topk:]] if d["id"] not in had}.values())[:SECOND]
            said, reply, words = self.look(title, relation, more, several, PAGE, dates)
            out = {"said": said, "look": 2, "from": more, "T": [*out["T"], reply], "words": [*out["words"], *words]}
        return out

    def both_sides(self, title: str, relation: str, ours: list[str], theirs: list[str], docs: list[dict]) -> tuple[str | None, str]:
        """Which of the two the passages bear out: "k" the KB's, "t" the reader's, "both", "none"; None when the reply cannot be read."""
        has = [d for d in docs if any(visible(v, text_of(d, PASSAGE)) for v in theirs)][:2] or docs[:2]
        found = {d["id"]: d for d in [*has, *self.search.search(f"{title} {ours[0]}", k=self.topk)]}
        flip = zlib.crc32(f"{title}|{relation}".encode()) & 1
        a, b = ("; ".join(x[:3]) for x in ((theirs, ours) if flip else (ours, theirs)))
        reply = self.helper.ask(HEAR.format(passages=shown([found[i] for i in sorted(found)], PAGE), title=title, relation=relation, a=a, b=b), 8)
        word = first_word(reply)
        return {"a": "t" if flip else "k", "b": "k" if flip else "t", "both": "both", "neither": "none", "none": "none"}.get(word), reply

    def few(self, names: list[str], relation: str) -> list[str]:
        """The reader may give several names. Under a relation that hardly ever has several objects only its first one is put in."""
        code = self.kg.rel_code.get(relation, self.kg.rel_code.get(relation.lower()))
        return names[:1] if code is not None and self.mu[code] < OPEN or names and is_date(names[0]) else names

    # ---- a fact of the KB
    def named_alike(self, a: list, b: list) -> bool:
        """agree() as far as the names settle it."""
        return any(alike(x, y) or (i is not None and i in self.rows_named(y)) or (j is not None and j in self.rows_named(x)) for x, i in a for y, j in b)

    def hear(self, row: int, relation: str, audit: bool = False) -> dict:
        kg, title = self.kg, self.kg.title(row)
        mu = float(self.mu[kg.rel_code[relation]])
        got = self.read(title, relation, self.search.search(f"{title} {relation}", k=DEEP), mu >= OPEN)
        said, m = got["said"], self.helper.ask(KNOW.format(title=title, relation=relation))
        known = values(m, title, mu >= OPEN)
        rows, plain = self.direct(row, relation), lambda names: [(n, None) for n in names]
        ks = [(kg.title(r), r) for r in rows]
        kt = self.agree(title, relation, ks, plain(said)) if said else None
        km = self.agree(title, relation, ks, plain(known)) if known else None
        tm = self.agree(title, relation, plain(said), plain(known)) if said and known else None
        ruling = said_last = each = None
        if said and not kt and ks:
            ruling, said_last = self.both_sides(title, relation, [t for t, _ in ks], self.few(said, relation), got["from"])
        elif said and len(ks) > 1:
            each = [self.named_alike([x], plain(said)) for x in ks[:EACH]]
            if not any(each):
                each = [self.agree(title, relation, [x], plain(said)) for x in ks[:EACH]]
        back = [r for r in self.other_side(row, relation) if any(alike(kg.title(r), v) or r in self.rows_named(v) for v in said)]
        rec = {"row": row, "id": kg.id(row), "title": title, "relation": relation, "kb": [kg.id(r) for r in rows], "kb_titles": [t for t, _ in ks],
               "said": said, "look": got["look"], "known": known, "ruling": ruling, "each": each,
               "shows": [kg.title(back[0])] if back else [self.title_for(relation, v) for v in self.few(said, relation)],
               "kt": kt, "km": km, "tm": tm, "back": bool(back), "mu": mu, "fame": int(self.names_it[row]), "pk": self.share(relation, rows),
               "pt": self.share(relation, [r for v in said for r in self.rows_named(v)]), "passages": [d["id"] for d in got["from"]],
               "replies": {"T": got["T"], "M": m, "H": said_last}}
        if got["words"]:
            rec["words"] = got["words"]
        return dict(rec, audit=True) if audit else rec

    def worth_of(self, rec: dict, name: str) -> dict:
        way = way_of(name)
        with self.lock:
            if name not in self.held:
                self.held[name] = count(self.tested_on, way, self.edges)
            held = self.held[name]
        return worth(held, rec, way, self.edges)

    # ---- what the KB does not have
    def itself(self, fact: str, relations: list[str]) -> str | None:
        """The relation of an entry that is what was asked for, under the same or another name; None when the entry has only other things
        ("director of photography" for the director) or a first step ("father" for the grandfather). Asked once for the same words."""
        by, at = {loose(r): r for r in relations}, (loose(fact), tuple(relations))
        if at[0] in by:
            return by[at[0]]
        if not relations:
            return None
        if at not in self.same_thing:
            reply = loose(self.helper.ask(ITSELF.format(relations="; ".join(relations), fact=fact), 32))
            inside = [n for n in by if f" {n} " in f" {reply} "]
            self.same_thing[at] = by.get(reply) or (None if not inside or reply.startswith("none") or " is none" in reply else by[max(inside, key=len)])
        return self.same_thing[at]

    @staticmethod
    def can_fill(name: str, fact: str) -> bool:
        k = loose(fact)
        return k not in VAGUE and k != loose(name) and len(k.split()) <= LABEL

    def entity_for(self, name: str) -> str:
        """How the KB calls what the passages name, when the name leads to one entity only."""
        how, rows = self.kg.find(name)
        return self.kg.title(rows[0]) if how == "exact" and len(rows) == 1 else name

    def gap(self, name: str, row: int | None, fact: str) -> dict:
        """What the passages say about something the KB does not have. row: the entity, None when the KB does not know the name."""
        title = name if row is None else self.kg.title(row)
        at = (f"name {loose(name)}" if row is None else self.kg.id(row)), loose(fact)
        with self.lock:
            mine = self.locks.setdefault(("gap", *at), threading.Lock())
        with mine:
            if at not in self.gaps:
                got = self.read(title, fact, self.search.search(f"{title} {fact}", k=self.topk), False, asks_for_time(fact))      # the agent's own search
                rec = {"at": at[0], "ask": at[1], "title": title, "fact": fact, "said": got["said"], "look": got["look"],
                       "shows": [self.entity_for(v) for v in self.few(got["said"], fact.strip())], "passages": [d["id"] for d in got["from"]], "replies": got["T"]}
                if got["words"]:
                    rec["words"] = got["words"]
                with self.lock:
                    append(self.gap_path, rec)
                    self.gaps[at] = rec
            return self.gaps[at]

    # ---- what each of them is worth
    def tested(self, n: int, seed: int, workers: int) -> dict:
        self.settings.update(version=VERSION, deep=DEEP, own=OWN, second=SECOND, pull=PULL)
        path = os.path.join(self.folder, "trust.json")
        if os.path.exists(path):
            old = json.load(open(path, encoding="utf-8"))
            if old["settings"] != self.settings:
                raise SystemExit(f"[council2] STOP: {self.folder} was made with other settings; use another folder\n  there {old['settings']}\n"
                                 f"  here  {self.settings}")
            self.tested_on, self.edges = [self.done[r, rel] for r, rel in old["facts"]], old["edges"]
            return old["trust"]
        t0, facts = time.time(), self.picks(n, seed)
        print(f"[council2] audit: {len(facts)} facts picked at random, each witness heard alone, both sides heard where they differ", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda x: self.check(*x, True), facts))
        self.tested_on = recs
        self.edges = [float(x) for x in np.percentile([r["fame"] for r in recs] or [0], [100 / 3, 200 / 3])]
        self.spent = [self.helper.calls, self.helper.read, self.helper.wrote]
        held = count(recs, STANDARD, self.edges)
        trust, keys = {w: overall(held[w])[0] for w in held}, {w: overall(held[w])[1] for w in held}
        for r in recs[:6]:                                      # to see in the log how the replies look
            print(f"[council2]   {r['title']} | {r['relation']} | KB: {'; '.join(r['kb_titles'][:3])} | reader, look {r['look']}: {r['replies']['T'][-1][:90]!r} | "
                  f"the model: {r['replies']['M'][:70]!r}" + (f" | both sides heard: {r['replies']['H'][:20]!r} -> {r['ruling']}" if r["replies"]["H"] else ""), flush=True)
        said, heard = [r for r in recs if r["said"]], [r for r in recs if r["replies"]["H"]]
        ends = {x: sum(r["ruling"] == x for r in heard) for x in ("t", "k", "both", "none", None)}
        print(f"[council2] the passages give an object for {len(said)} of {len(recs)}, {sum(r['look'] == 2 for r in said)} of them in the second look; the model names "
              f"one for {sum(bool(r['known']) for r in recs)}. Another object than the KB's: {len(heard)}; both sides heard, the reader stands by its word "
              f"{ends['t']} times, goes over to the KB's {ends['k']}, says both {ends['both']}, neither {ends['none']}, no clear reply {ends[None]}", flush=True)
        if n >= 400 and min(keys["K"], keys["T"]) < FEW:
            raise SystemExit(f"[council2] STOP: too few facts on which two witnesses agree ({keys}), so nobody can be tested; see the replies above and in {self.path}")
        out = {"trust": trust, "keys": keys, "held": held, "edges": self.edges, "settings": self.settings, "facts": [list(x) for x in facts],
               "seconds": round(time.time() - t0), "spent": self.spent}
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(path + ".part", path)
        fame = ", ".join(f"{(h + PULL * trust['M']) / (k + PULL):.2f} ({k})" for h, k in (held["M"].get(str(i), (0, 0)) for i in range(3)))
        print(f"[council2] worth, without an answer key: KB {trust['K']:.2f} ({keys['K']} keys), passages {trust['T']:.2f} ({keys['T']}), the model itself "
              f"{trust['M']:.2f} ({keys['M']}; from little-known to well-known entities {fame}); {out['seconds']} s", flush=True)
        return trust


class Council2View(View):
    """The KB one episode sees through the council. The episode sets `fact` before it opens an entry; `did` keeps what became of it."""

    def __init__(self, council: Council2, name: str = "2d"):
        super().__init__(council.kg)
        self.council, self.name, self.way, self.fact, self.did = council, name, way_of(name), "", []

    def lookup(self, name: str):
        text, rec = super().lookup(name)
        if rec["how"] != "exact" and self.way["fill"] and name.strip() and self.council.can_fill(name, self.fact):
            g = self.council.gap(name.strip(), None, self.fact)
            put = g["shows"] if g["look"] <= self.way["looks"] else []
            self.did.append({"title": name, "fact": self.fact, "by": "nobody", "did": {}, "filled": put, "known": False})
            if put:
                text += "\n" + "\n".join(SEP.join((name.strip(), self.fact.strip(), v)) for v in put)
            elif self.way["say"]:
                text += "\n" + NOT_KNOWN.format(fact=self.fact.strip())
        return text, rec

    def entry(self, row: int, added) -> str:
        kg, council, title, way = self.kg, self.council, self.kg.title(row), self.way
        facts, n = kg.facts(row), kg.n_facts(row)
        direct, back = facts[:n], facts[n:]
        relations = sorted({f[1] for f in direct})
        about, who = council.asked(title, relations, self.fact)
        open_to = way["fill"] and who != "name" and council.can_fill(title, self.fact)
        if open_to and (same := council.itself(self.fact, relations)):
            open_to, about = False, [same, *(r for r in about if r != same)]         # the KB has it, under this name
        did, changed = {}, {}
        for r in about:
            rec = council.check(row, r)
            what, stay, k, t = settle(rec, council.worth_of(rec, self.name), way)
            did[r] = "taken out" if what == "replaced" and not way["put"] else what
            if what != "kept":                                   # the passages' objects, and do they come before the KB's?
                changed[r] = what, stay, list(dict.fromkeys(rec["shows"])) if way["put"] and stands(rec, way)[0] else [], what != "open" or t >= k
        lines, done, notes, objects = [], set(), [], [kg.id(int(o)) for o in kg.fact_obj[int(kg.fact_off[row]):int(kg.fact_off[row + 1])]]
        for (s, r, o), i in zip(direct, objects):
            if r in changed:
                what, stay, new, _ = changed[r]
                if what in ("replaced", "both") and r not in done:       # the passages' object stands where the KB's stood
                    done.add(r)
                    lines += [(s, r, v) for v in new]
                if what in ("replaced", "open") or (what == "trimmed" and i not in stay) or (what == "both" and o in new):
                    continue
            lines.append((s, r, o))
        for r, (what, _, new, ahead) in changed.items():
            if what == "open":                                   # no object stands as a fact
                ours = [o for _, x, o in direct if x == r]
                notes.append(not_sure(r, [new, ours] if ahead else [ours, new]))
        new = {v for what, _, vs, _ in changed.values() if what in ("replaced", "both") for v in vs}
        lines += [f for f in back if f[0] not in new]            # now stated from this side
        filled = None
        if open_to:
            g, here = council.gap(title, row, self.fact), {loose(o) for _, r, o in lines if r in about}
            filled = [v for v in g["shows"] if loose(v) not in here] if g["look"] <= way["looks"] else []
            lines += [(title, self.fact.strip(), v) for v in filled]
            if way["say"] and (not g["shows"] or g["look"] > way["looks"]):
                notes.append(NOT_KNOWN.format(fact=self.fact.strip()))
        self.did.append({"title": title, "fact": self.fact, "by": who, "did": did, "filled": filled, "known": True})
        if not changed and not filled:
            return "\n".join([super().entry(row, added), *notes])
        if len(lines) > MAX_FACTS:                               # what was asked for is not what the cut takes away
            asked = {*about, self.fact.strip()}
            lines.sort(key=lambda f: f[1] not in asked)
            lines, rest = lines[:MAX_FACTS], len(lines) - MAX_FACTS
        else:
            rest = 0
        lines.sort(key=lambda f: f[1].lower())
        return "\n".join([SEP.join(f) for f in lines] + ([f"... and {rest} more facts"] if rest else []) + notes)
