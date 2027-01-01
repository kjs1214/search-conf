"""The council (council.sh): a layer under the KB's tool. Before the tool hands over a fact an agent asked for, three witnesses are
heard, each alone and without the words of the others:

  K  the KB: the objects of its entry under the relation that was asked for
  T  the passages: a search of its own for the entity and the relation, read by the model, which does not see the KB's object. What it
     says counts only when the passages have it: the object itself, or words the model can point to ("Indian film director" for India)
  M  the model itself: the same question without any source

What they say is weighed, and the KB's place in the answer shows the outcome: the KB's object when it holds, the object the passages
give when that one holds, nothing when neither does. The agent, its instruction and the form of the answer stay as they are.

How much each witness is worth is found out before the first question and without an answer key (audit): facts of the KB are picked at
random, the three are heard, and where two of them agree they are the key for the third. No question, no reference answer and no list
of wrong facts is read here. Wrong objects agree by chance only, so an agreement counts for more the rarer the object is.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import BadRequestError

from .io import append, read_jsonl
from .kg import FAMILY, MAX_FACTS, SEP, View
from .llm import LLM
from .text import is_unknown, key, loose, strip_paren

VERSION = "council1"
SURE, FAIR = 0.6, 0.4        # an object holds from SURE; under FAIR the KB's is not shown any more
EVEN = 0.5                   # ... and the passages' takes its place when it is more likely right than not
AUDIT = 600                  # facts of the audit
MIN_FACTS = 8                # ... about entities with at least so many facts
ONE = 0.1                    # ... under relations that have several objects for at most this share of their subjects
EMPTY = ("instance of", "subclass of", "given name", "family name")      # ... and that say more than its kind and its name
FEW = 10                     # with fewer keys than this a witness gets UNTRIED
UNTRIED = 0.75
PASSAGE = 2000               # characters of a passage the reader sees
MAX_VALUES, MAX_WORDS = 3, 12
OPEN = 0.1                   # relations with several objects as often as this: a reader's commas separate objects

READ = """Passages:
{passages}

Complete this triple from what the passages say: {title} | {relation} | ?
Use only the passages, not what you know yourself. Reply with the missing object alone, copied from the passages (several: separated by ";"). If the passages do not say it about {title}, reply: not stated"""
WHERE = """Passages:
{passages}

Which words of the passages say this: {title} | {relation} | {value}
Reply with these words alone, exactly as they stand in the passages (ten words at most). If no words there say it, reply: none"""
KNOW = """Complete this triple from what you know: {title} | {relation} | ?
Reply with the missing object alone (several: separated by ";"). If you do not know it, reply: unknown"""
WHICH = """Somebody opens the entry of "{title}" in a knowledge base and needs: {fact}
The entry has these relations: {relations}
Which of them give what is needed, or the first step towards it? A relation can have another name than what is needed ("nationality" is under "country of citizenship"), and it can be only the first step ("wife's birthplace" begins with "spouse").
Reply with the names of the relations as written above (several: separated by ";"), or: none"""
SAME = """Two sources complete the triple {title} | {relation} | ?
A: {a}
B: {b}
Do they agree? They do when A and B mean the same (another form of the name, a fuller or shorter one, another spelling, a country for its adjective), when one is only more exact than the other (a town for the country it is in), and, if they give several, when one of them is the same. They do not when they name different people, places or things. Reply yes or no."""
NOTHING = re.compile(r"(?:not (?:stated|mentioned|specified|given|available|provided|known|found|applicable|in the)|unknown|unclear|unsure|none|null|n a|"
                     r"no (?:information|such|answer|object|known|specific|data)|i (?:do not|don t|am not|cannot|can t)|there (?:is|are) no|"
                     r"it is (?:not|unknown)|cannot|unable|the passages?|passages? \d)\b")


def values(reply: str, title: str, several: bool = False) -> list[str]:
    """The names in a witness's reply, [] when it gives none."""
    line = next((x for x in (reply or "").splitlines() if x.strip()), "").strip()
    line = re.sub(r"^(?:the\s+)?(?:missing\s+)?(?:answer|object)(?:\s+is\b\s*:?|\s*:)\s*", "", line, flags=re.I)
    if SEP in line:                                              # it repeated the triple
        line = line.split(SEP)[-1]
    parts = line.split(";")
    if several and len(parts) == 1:
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", line)
    out, itself = [], {loose(title), loose(strip_paren(title))}
    for p in parts:
        v = p.strip().strip("\"'“”‘’*").strip().rstrip(".").strip()
        k = loose(v)
        if not k or NOTHING.match(k) or is_unknown(v) or len(k.split()) > MAX_WORDS or k in itself:
            continue
        if k not in map(loose, out):
            out.append(v)
    return out[:MAX_VALUES]


def visible(name: str, text: str) -> bool:
    """Does the name stand in the text: as it is, or all its words?"""
    k, t = loose(name), f" {loose(text)} "
    return f" {k} " in t or all(f" {w} " in t for w in k.split())


def pointed(words: str, title: str, text: str) -> bool:
    """Do the words the reader points to stand in the text, one after the other, and are they more than the entity's name?"""
    parts = [loose(p) for p in re.split(r"\.\.\.|…", words)]
    parts = [p for p in parts if p]
    return bool(parts) and not NOTHING.match(parts[0]) and all(f" {p} " in f" {loose(text)} " for p in parts) and " ".join(parts) not in loose(title)


def alike(a: str, b: str) -> bool:
    """The same name by its letters: equal without case, accents, punctuation and what stands in parentheses at the end, or all the
    words (two or more) of one are in the other."""
    x, y = ({loose(n), loose(strip_paren(n))} - {""} for n in (a, b))
    if x & y:
        return True
    small, big = sorted((set(min(z, key=len, default="").split()) for z in (x, y)), key=len)
    return len(small) >= 2 and small <= big


def weigh(trust: dict, mu: float, text: str | None, model: str | None, pk: float, pt: float, back: float = 0.0) -> tuple[float, float]:
    """(probability that the KB's object is right, that the passages' other object is).
    trust: how often each witness is right, {"K", "T", "M"}. mu: the share of subjects with several objects under the relation (both
    can be right). text: what the passages say against the KB, None (nothing) or "other". model: None, "k" (the KB's object), "t" (the
    passages'), "other". pk, pt: how often the two objects stand under the relation, so how easily a wrong word hits them by chance.
    back: the trust in a statement of the KB from the other side ("D | child | X" for the father of X) that names the passages' object."""
    k, t, m = trust["K"], trust["T"], trust["M"]
    total = right_k = right_t = 0.0
    for K in (1, 0):
        for T in ((1, 0) if text else (0,)):
            for M in ((1, 0) if model == "other" else (0,)):
                p = mu ** max(K + T + M - 1, 0) * (k if K else 1 - k)
                if text:
                    p *= t if T else 1 - t
                if model == "k":
                    p *= m if K else (1 - m) * pk
                elif model == "t":
                    p *= m if T else (1 - m) * pt
                elif model == "other":
                    p *= m if M else 1 - m
                if back:
                    p *= back if T else (1 - back) * pt
                total, right_k, right_t = total + p, right_k + p * K, right_t + p * T
    return right_k / total, right_t / total


def verdict(rec: dict, trust: dict, how: str = "write") -> tuple[str, float, float]:
    """What becomes of the KB's objects in the answer: kept; left (nobody can tell: also as they are); replaced by the passages' object;
    both (that object and the KB's); hidden. how: "write"; "hide" shows nothing where "write" puts in the passages' object; "text"
    always goes by the passages, whoever is worth more; "vote" counts heads: two against one, and without two the KB's stays."""
    against = "other" if rec["said"] and not rec["kt"] else None
    if rec["kt"]:
        return "kept", 1.0, 1.0
    if how == "text":
        return ("replaced", 0.0, 1.0) if against else ("kept", 1.0, 0.0)
    if how == "vote":
        return ("kept", 1.0, 0.0) if rec["km"] else ("replaced", 0.0, 1.0) if against and rec["tm"] else ("left", 0.5, 0.5)
    model = None if not rec["known"] else "k" if rec["km"] else "t" if against and rec["tm"] else "other"
    back = 0.0
    if against and rec["back"]:                                  # a parent who names the child may be the father or the mother
        back = trust["K"] * (0.5 if rec["relation"] in ("father", "mother") else 1)
    k, t = weigh(trust, rec["mu"], against, model, rec["pk"], rec["pt"], back)
    if k >= SURE:
        did = "kept"
    elif k < FAIR:
        did = "replaced" if against and t >= EVEN else "hidden"
    else:
        did = "both" if against and t >= SURE else "left"
    if how == "hide":
        did = {"replaced": "hidden", "both": "left"}.get(did, did)
    return did, k, t


class Helper(LLM):
    """The model that is served, asked one short question at a time, without thinking; it counts what that costs."""

    def __init__(self, model, base_url):
        super().__init__(model, base_url)
        self.lock, self.calls, self.read, self.wrote = threading.Lock(), 0, 0, 0

    def ask(self, text: str, max_tokens: int = 64) -> str:
        for i in range(5):
            try:
                r = self.c.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": text}], temperature=0.0, max_tokens=max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                break
            except BadRequestError:
                raise
            except Exception:
                if i == 4:
                    raise
                time.sleep(2 * 2 ** i)
        with self.lock:
            self.calls += 1
            if r.usage:
                self.read, self.wrote = self.read + r.usage.prompt_tokens, self.wrote + r.usage.completion_tokens
        return (r.choices[0].message.content or "").strip()


class Council:
    """The witnesses of one KB, one corpus and one model. What they said about a fact is kept in folder/checks.jsonl and asked once."""

    def __init__(self, kg, search, helper, folder, topk: int = 3, audit: int = AUDIT, seed: int = 1, workers: int = 32):
        self.kg, self.search, self.helper, self.folder, self.topk = kg, search, helper, folder, topk
        self.settings = {"version": VERSION, "model": helper.model, "topk": topk, "audit": audit, "seed": seed, "facts": len(kg.fact_rel),
                         "wrong": getattr(kg, "wrong", 0), "deleted": getattr(kg, "deleted", 0), "passages": len(search.docs)}
        os.makedirs(folder, exist_ok=True)
        self.lock, self.locks, self.stats, self.maps = threading.Lock(), {}, {}, {}
        # how many subjects a relation has, and how many of them with several objects
        n = len(kg.fact_off) - 1
        pair = np.sort(kg.fact_rel.astype(np.int64) * n + np.repeat(np.arange(n, dtype=np.int64), np.diff(kg.fact_off)))
        first = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]])
        rel, size = pair[first] // n, np.diff(np.r_[first, len(pair)])
        subjects = np.bincount(rel, minlength=len(kg.relations))
        self.mu = np.bincount(rel[size > 1], minlength=len(kg.relations)) / np.maximum(subjects, 1)
        self.spent = [0, 0, 0]                                  # what an audit cost in this run: questions, tokens read, tokens written
        self.path = os.path.join(folder, "checks.jsonl")
        self.done = {(r["row"], r["relation"]): r for r in read_jsonl(self.path)}
        self.trust = self.tested(audit, seed, workers)

    # ---- what the KB says
    def direct(self, row: int, relation: str) -> list[int]:
        return list(dict.fromkeys(self.kg.objects(row, relation)))

    def other_side(self, row: int, relation: str) -> list[int]:
        """Who names this entity from the other side of a family relation, as far as the entry shows it."""
        kg, have = self.kg, {(r, o) for r in FAMILY for o in self.kg.objects(row, r)} if relation in FAMILY else set()
        a, b, out = int(kg.back_off[row]), int(kg.back_off[row + 1]), []
        for r, s in zip(kg.back_rel[a:b], kg.back_sub[a:b]):
            r, s = kg.relations[int(r)], int(s)
            if r in FAMILY.get(relation, ()) and not any((x, s) in have for x in FAMILY[r]):
                out.append(s)
        return out

    def _of(self, relation: str) -> np.ndarray:
        """The objects of all facts with this relation, sorted."""
        with self.lock:
            if relation not in self.stats:
                self.stats[relation] = np.sort(self.kg.fact_obj[self.kg.fact_rel == self.kg.rel_code[relation]])
            return self.stats[relation]

    def share(self, relation: str, rows) -> float:
        """How often one of these entities is the object of the relation (the most frequent of them; never zero)."""
        obj = self._of(relation)
        n = [int(np.searchsorted(obj, r, "right") - np.searchsorted(obj, r, "left")) for r in rows]
        return max([*n, 1]) / max(len(obj), 1)

    def rows_named(self, name: str) -> list[int]:
        """Every entity this name leads to, also where a title of its own goes first in the KB's tool."""
        kg = self.kg
        return list(dict.fromkeys(kg.named("n", key(name)) + kg.named("l", loose(name))))

    def title_for(self, relation: str, name: str) -> str:
        """How the KB calls what the passages name: of the entities with this name the one that is most often the object of the
        relation. When several have the name and none ever is, the name stays as it stands in the passages."""
        kg, base = self.kg, loose(strip_paren(name))
        rows = self.rows_named(name) or (kg.named("b", base) if base else [])
        if len(rows) == 1:
            return kg.title(rows[0])
        obj = self._of(relation)
        n = {r: int(np.searchsorted(obj, r, "right") - np.searchsorted(obj, r, "left")) for r in rows}
        best = max(rows, key=lambda r: (n[r], kg.n_facts(r), -r), default=None)
        return kg.title(best) if best is not None and n[best] else name

    # ---- hearing the three
    def agree(self, title: str, relation: str, a: list, b: list) -> bool:
        """a, b: [(name, its entity or None)]. By the names and the KB's other names for its entities; when these do not settle it,
        the model is asked."""
        for x, i in a:
            for y, j in b:
                if alike(x, y) or (i is not None and i in self.rows_named(y)) or (j is not None and j in self.rows_named(x)):
                    return True
        show = lambda side: "; ".join(n for n, _ in side[:8])
        return self.helper.ask(SAME.format(title=title, relation=relation, a=show(a), b=show(b)), 4).lower().startswith("yes")

    def hear(self, row: int, relation: str, audit: bool = False) -> dict:
        kg, title = self.kg, self.kg.title(row)
        docs = self.search.search(f"{title} {relation}", k=self.topk)
        text = "\n\n".join(f"[{i}] " + f"{d['title']}. {d['text']}"[:PASSAGE] for i, d in enumerate(docs, 1))
        mu = float(self.mu[kg.rel_code[relation]])
        ask = dict(title=title, relation=relation)
        reply = {"T": self.helper.ask(READ.format(passages=text or "(none)", **ask)), "M": self.helper.ask(KNOW.format(**ask))}
        said, words = [], []
        for v in values(reply["T"], title, mu >= OPEN):
            if not visible(v, text):                             # read off other words ("Indian"), or not read there at all
                words.append(self.helper.ask(WHERE.format(passages=text, value=v, **ask)))
                if not pointed(words[-1], title, text):
                    continue
            said.append(v)
        known = values(reply["M"], title, mu >= OPEN)
        rows, plain = self.direct(row, relation), lambda names: [(n, None) for n in names]
        ks = [(kg.title(r), r) for r in rows]
        kt = self.agree(title, relation, ks, plain(said)) if said else None
        km = self.agree(title, relation, ks, plain(known)) if known else None
        tm = self.agree(title, relation, plain(said), plain(known)) if said and known else None
        back = [r for r in self.other_side(row, relation) if any(alike(kg.title(r), v) or r in self.rows_named(v) for v in said)]
        rec = {"row": row, "id": kg.id(row), "title": title, "relation": relation, "kb": [kg.id(r) for r in rows], "kb_titles": [t for t, _ in ks],
               "said": said, "known": known, "shows": [kg.title(back[0])] if back else [self.title_for(relation, v) for v in said],
               "kt": kt, "km": km, "tm": tm, "back": bool(back), "mu": mu, "pk": self.share(relation, rows),
               "pt": self.share(relation, [r for v in said for r in self.rows_named(v)]), "passages": [d["id"] for d in docs],
               "replies": reply}
        if words:
            rec["words"] = words
        return dict(rec, audit=True) if audit else rec

    def check(self, row: int, relation: str, audit: bool = False) -> dict:
        """What the three say about a fact of the KB; heard once, whoever asks."""
        at = (row, relation)
        with self.lock:
            mine = self.locks.setdefault(at, threading.Lock())
        with mine:
            if at not in self.done:
                rec = self.hear(row, relation, audit)
                with self.lock:
                    append(self.path, rec)
                    self.done[at] = rec
            return self.done[at]

    def asked(self, title: str, relations: list[str], fact: str) -> tuple[list[str], str]:
        """Which relations of an entry a request is about, and who said so: the "name" of the relation or the "model"."""
        k = loose(fact)
        if not k or not relations:
            return [], "nobody"
        by = {loose(r): r for r in relations}
        inside = [] if "in law" in k else [n for n in by if f" {n} " in f" {k} "]
        first = [n for n in inside if f"{k} ".startswith(n + " ")]
        if first:                                                # "father", and "father's place of birth" begins with the father
            return [by[max(first, key=len)]], "name"
        at = (title, k, tuple(relations))
        if at not in self.maps:
            reply = self.helper.ask(WHICH.format(title=title, fact=fact[:400], relations="; ".join(relations)))
            names = [loose(p) for p in reply.replace("\n", ";").split(";")]
            found = [by[n] for n in names if n in by]
            if not found and names[0] != "none":                 # it wrote a sentence: the relations that are named in it
                found = [r for n, r in by.items() if f" {n} " in f" {loose(reply)} "]
            self.maps[at] = list(dict.fromkeys(found or [by[n] for n in inside]))[:3]
        return self.maps[at], "model"

    # ---- what each of them is worth
    def picks(self, n: int, seed: int) -> list[tuple[int, str]]:
        """Facts for the audit: a passage at random, the entity its title names when only one has that name, one of its relations that
        say something and mostly have a single object."""
        kg, docs, rng = self.kg, self.search.docs, random.Random(seed)
        fit = [self.mu[i] <= ONE and r not in EMPTY for i, r in enumerate(kg.relations)]
        out: dict[int, str] = {}
        for _ in range(500 * n):
            if len(out) >= n:
                break
            rows = kg.named("n", key(docs[rng.randrange(len(docs))]["title"]))
            if len(rows) != 1 or rows[0] in out or kg.n_facts(rows[0]) < MIN_FACTS:
                continue
            a, b = int(kg.fact_off[rows[0]]), int(kg.fact_off[rows[0] + 1])
            have = sorted({int(r) for r in kg.fact_rel[a:b] if fit[int(r)]})
            if have:
                out[rows[0]] = kg.relations[rng.choice(have)]
        return list(out.items())

    def tested(self, n: int, seed: int, workers: int) -> dict:
        path = os.path.join(self.folder, "trust.json")
        if os.path.exists(path):
            old = json.load(open(path, encoding="utf-8"))
            if old["settings"] != self.settings:
                raise SystemExit(f"[council] STOP: {self.folder} was made with other settings; use another folder\n  there {old['settings']}\n"
                                 f"  here  {self.settings}")
            return old["trust"]
        t0, facts = time.time(), self.picks(n, seed)
        print(f"[council] audit: {len(facts)} facts picked at random, each witness heard alone", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            recs = list(ex.map(lambda x: self.check(*x, True), facts))
        self.spent = [self.helper.calls, self.helper.read, self.helper.wrote]
        out = dict(grade(recs), settings=self.settings, facts=[list(x) for x in facts], seconds=round(time.time() - t0), spent=self.spent)
        w, k, share = out["trust"], out["keys"], lambda x: f"{100 * sum(bool(r[x]) for r in recs) / max(len(recs), 1):.0f} %"
        for r in recs[:6]:                                      # to see in the log how the replies look
            print(f"[council]   {r['title']} | {r['relation']} | KB: {'; '.join(r['kb_titles'][:3])} | reader of the passages: {r['replies']['T'][:90]!r}"
                  f"{' (pointing to ' + repr(r['words'][0][:60]) + ')' if r.get('words') else ''} | the model: {r['replies']['M'][:90]!r}", flush=True)
        off = [r for r in recs if r.get("words")]
        print(f"[council] the passages give an object for {share('said')} of them, the model names one for {share('known')}. The reader's object did not "
              f"stand in the passages {len(off)} times; {sum(bool(r['said']) for r in off)} times it pointed to words there that say so", flush=True)
        if n >= 400 and min(k["K"], k["T"]) < FEW:
            raise SystemExit(f"[council] STOP: too few facts on which two witnesses agree ({k}), so nobody can be tested; see the replies above and in {self.path}")
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(path + ".part", path)
        print(f"[council] worth, without an answer key: KB {w['K']:.2f} ({k['K']} keys), passages {w['T']:.2f} ({k['T']}), the model itself "
              f"{w['M']:.2f} ({k['M']}); {out['seconds']} s", flush=True)
        return w


def grade(recs: list[dict]) -> dict:
    """Where two witnesses agree they are the key for the third. {"trust": {...}, "keys": how many keys each was held against}."""
    held = {"K": [bool(r["kt"] or r["km"]) for r in recs if r["tm"]],
            "T": [bool(r["kt"] or r["tm"]) for r in recs if r["km"] and r["said"]],
            "M": [bool(r["km"] or r["tm"]) for r in recs if r["kt"] and r["known"]]}
    worth = {w: min(max((sum(v) + 1) / (len(v) + 2), 0.02), 0.98) if len(v) >= FEW else UNTRIED for w, v in held.items()}
    return {"trust": worth, "keys": {w: len(v) for w, v in held.items()}}


class CouncilView(View):
    """The KB one episode sees through the council: the entry as View shows it, but for the facts it was asked for. The episode sets
    `fact` before it opens an entry; `did` keeps what became of them."""

    def __init__(self, council: Council, how: str = "write"):
        super().__init__(council.kg)
        self.council, self.how, self.fact, self.did = council, how, "", []

    def entry(self, row: int, added) -> str:
        kg, council, title = self.kg, self.council, self.kg.title(row)
        facts, n = kg.facts(row), kg.n_facts(row)
        direct, back = facts[:n], facts[n:]
        changed, did = {}, {}
        about, who = council.asked(title, sorted({f[1] for f in direct}), self.fact)
        for r in about:
            rec = council.check(row, r)
            did[r], k, t = verdict(rec, council.trust, self.how)
            if did[r] in ("replaced", "both", "hidden"):
                changed[r] = did[r], [] if did[r] == "hidden" else list(dict.fromkeys(rec["shows"]))
        self.did.append({"title": title, "fact": self.fact, "by": who, "did": did})
        if not changed:
            return super().entry(row, added)
        lines, put = [], set()
        for s, r, o in direct:
            if r in changed:
                what, new = changed[r]
                if r not in put:                                 # the passages' object stands where the KB's stood
                    put.add(r)
                    lines += [(s, r, v) for v in new]
                if what != "both" or o in new:
                    continue
            lines.append((s, r, o))
        new = {v for _, vs in changed.values() for v in vs}
        lines += [f for f in back if f[0] not in new]            # now stated from this side
        lines.sort(key=lambda f: f[1].lower())
        shown = [SEP.join(f) for f in lines[:MAX_FACTS]]
        if len(lines) > MAX_FACTS:
            shown.append(f"... and {len(lines) - MAX_FACTS} more facts")
        return "\n".join(shown) if shown else f'"{title}" is in the KB but has no facts.'
