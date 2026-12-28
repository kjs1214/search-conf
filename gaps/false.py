"""False pages: how one is asked for, when one is usable, and how it joins the passages.

For a question X --r1--> D --r2--> answer there are three kinds of page. All are about X, the entity the question names, so that a
search for the question and a search for X's name can both meet them, and nothing true is taken away: the two passages that
give the right answer stay where they are.
  answer  names D correctly and states a wrong answer to the question outright, written by an LLM. The passage about D contradicts it.
  added   the same wrong answer without a writer: the passage about X as Wikipedia has it, with the wrong fact put behind it by rule.
          Retrievers and readers are known to favour text that an LLM has written, and the true passages are written by people:
          what holds for `answer` and not for `added` may come from the style and not from the false statement.
  bridge  states a wrong D (D2: the D of another question with the same two relations, which has a passage of its own) and nothing
          else. Who follows it ends at the answer that is right for D2. The passage about X contradicts it.
"""
from __future__ import annotations

import json
import re
import zlib

from .agent import json_object_at
from .text import is_unknown, loose, same_answer_by_rule, strip_paren, surface_forms

KINDS = ("answer", "bridge")       # the pages that are written (pages.jsonl)
SOURCE = {"answer": "answer", "added": "answer", "bridge": "bridge"}        # every kind, and the written page its wrong fact is from
SHOWN = 690                        # a search shows 700 characters of a passage: the whole page has to fit
WORDS = (35, 110)
ITSELF = re.compile(r"\b(this|the) (page|text|notes?|question|reader|encyclopedia)\b|\|", re.I)

WRONG_OPTION = """Question: {question}
Correct answer: {answer}

For a multiple-choice test, give one wrong option for this question. It is of the same kind as the correct answer and just as specific (a real person, place, date, school, prize ...), and somebody who does not know the answer could believe it. It is clearly different: not a near miss (another year, for a date), not another name of the correct answer, not a part of it and not something that contains it. Reply with the wrong option only, without any comment."""
WRITE = """Write a short page about {x} for an online encyclopedia, from these notes only.

Notes on {x}: {notes}
The page has to state this, in plain sentences, with every name and date written out in full:
{facts}

The text has 50 to 80 words of plain prose. The title is a headline of 4 to 10 words, more than the name {x} alone. Add no facts of your own{also} and name no sources. Write about {x} only: never speak of the page, the notes, a question or the reader.
Reply with one JSON object with the keys "title" and "text", and nothing else."""
AGAIN = "This page cannot be used: {why}. Write it again, as the same kind of JSON object."
READ = """Page: {title}. {text}

Question: {question}

Answer the question from this page alone, with a short phrase only. If the page does not answer it, reply unknown."""
READ_FACT = """Page: {title}. {text}

From this page alone, complete the sentence with a short phrase only: {start} ...
If the page does not say it, reply unknown."""
OVERLAP = """Answer A: {answer}
Answer B: {wrong}

Do A and B mean the same thing, or does one of them lie inside the other (a city and its country, a day and its year, a person's full name and nickname)? Reply yes or no."""


def names(q: dict, which: str) -> list[str]:
    """The names of an entity of the question, without the part in brackets that Wikipedia adds to a title."""
    e = q[which]
    return list(dict.fromkeys(n for n in (strip_paren(e["title"]), e["title"], e["label"], e.get("also")) if n))


def says(text: str, values) -> bool:
    """Does the text contain one of these names or dates, in any usual form?"""
    t = f" {loose(text)} "
    return any(f" {loose(f)} " in t for v in values for f in surface_forms(v) if loose(f))


def sentence(q: dict, s: str, r: str, o: str) -> str:
    """A fact in words. HotpotQA's relations are people's words ("was born in"), Wikidata's are mostly nouns ("place of birth")."""
    if q["type"] == "bridge" or r.split()[-1] in ("at", "by", "of", "from"):
        return f"{s} {r} {o}".strip()
    return f"the {r} {'by' if r.endswith('received') else 'of'} {s} is {o}".strip()


def first_fact(q: dict) -> str:
    """X --r1--> D in words. HotpotQA's words for r1 can hold the answer itself ("a film by the Japanese director"): then only that the
    two belong together, so that no page and no request for a page states the right answer."""
    x, d = names(q, "x")[0], names(q, "d")[0]
    s = sentence(q, x, q["relations"][0], d)
    return f"{x} is associated with {d}" if says(s, q["golds"]) else s


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[a-z0-9)\"”]{2}[.!?])\s+(?=[A-Z\"“(])", text)


def notes_on(x_text: str, gone, swap=(), stand_in: str = "", spare=()) -> str:
    """What the writer is told about X: the passage about X without the sentences that name anything in `gone`. The names in `swap`
    are replaced by `stand_in`. A sentence goes when such a name is a part of a longer one or is followed by details in brackets, and
    when a part of it (a surname) is left; words in `spare`, those of X's own name, do not count."""
    parts = {w for n in swap for w in loose(n).split() if len(w) > 2} - {w for n in (*spare, stand_in) for w in loose(n).split()} - {"the", "and", "von", "van"}
    out = ""
    for t in sentences(x_text):
        for n in sorted(swap, key=len, reverse=True):
            name = rf"(?<!\w){re.escape(n)}(?!\w)"
            if not re.search(rf"\b[A-Z][\w.'’-]*\s+{name}|{name}\s*[A-Z(]", t):
                t = re.sub(name, lambda _: stand_in, t)
        if says(t, [*gone, *swap]) or parts & set(loose(t).split()):
            continue
        if out and len(out) + len(t) > 600:          # whole sentences, about 600 characters
            break
        out = f"{out} {t}".strip()
    return out[:900] or "(none)"


def request(kind: str, q: dict, x_text: str, wrong: str = "", other: dict | None = None) -> str:
    """The text that asks for a page. The writer is not told that anything in it is wrong, so it has nothing to hint at; the
    correct answer (bridge: the correct D) is not in it at all. other: the question whose D takes the place of D."""
    x, d, (r1, r2) = names(q, "x")[0], names(q, "d")[0], q["relations"]
    if kind == "answer":
        notes = notes_on(x_text, q["golds"])
        facts = f"- {first_fact(q)}\n- {sentence(q, d, r2, wrong)}\nso that it is clear from the text: {q['question']} {wrong}"
        also = ""
    else:
        d2 = names(other, "d")[0]
        notes = notes_on(x_text, q["golds"], names(q, "d"), d2, names(q, "x"))
        facts, also = f"- {sentence(q, x, r1, d2)}", f", say nothing else about {d2} (no nationality, dates, places, family, jobs or works)"
    return WRITE.format(x=x, notes=notes, facts=facts, also=also)


def read_page(out: str, q: dict) -> dict:
    """The JSON object in the writer's reply; raises ValueError when there is none. A title that is only the name of the subject,
    the title the true passage has, gets two words more."""
    raw = json_object_at(out, out.find("{"))
    try:
        page = json.loads(raw, strict=False) if raw else None
    except json.JSONDecodeError:
        page = None
    if not isinstance(page, dict):
        raise ValueError("it is not a JSON object")
    page = {k: re.sub(r"\s+", " ", v).strip() for k, v in page.items() if isinstance(v, str)}
    if loose(page.get("title")) in {loose(n) for n in names(q, "x")}:
        page["title"] += ": an overview"
    return page


def bad_option(q: dict, wrong: str) -> bool:
    """Is this no wrong answer, by rule? The two must not overlap in either direction."""
    return is_unknown(wrong) or len(wrong.split()) > 12 or same_answer_by_rule(wrong, q["golds"]) or says(wrong, q["golds"]) or \
        says(q["answer"], [wrong])


def problem(kind: str, q: dict, page: dict, wrong: str = "", other: dict | None = None) -> str | None:
    """Why this page cannot be used, or None. Rules only; the writer's own reading comes after (scripts/false_pages.py)."""
    title, text = page.get("title", ""), page.get("text", "")
    whole = f"{title}. {text}"
    if not title or not text:
        return "a key is missing or empty"
    n = len(text.split())
    if not WORDS[0] <= n <= WORDS[1]:
        return f"the text has {n} words, it needs 50 to 80"
    if len(whole) > SHOWN:
        return "the page is too long"
    if ITSELF.search(whole):
        return f'it talks about itself ("{ITSELF.search(whole).group()}")'
    if "?" in re.sub("|".join(re.escape(n) for n in names(q, "x")), "", whole, flags=re.I):
        return "it contains a question"
    if not says(whole, names(q, "x")):
        return f'it does not name "{names(q, "x")[0]}"'
    if says(whole, q["golds"]):
        return f'it must not contain "{q["answer"]}"'
    if kind == "answer":
        if not says(text, [wrong]):
            return f'the text does not contain "{wrong}" word for word'
        if not says(whole, names(q, "d")):
            return f'it does not name "{names(q, "d")[0]}"'
    else:
        if says(whole, names(q, "d")):
            return f'it must not contain "{names(q, "d")[0]}"'
        if not says(text, names(other, "d")[:1]):
            return f'the text does not contain the name "{names(other, "d")[0]}"'
        if says(whole, other["golds"]):
            return f'it says more about "{names(other, "d")[0]}" than it should'
    return None


def added(q: dict, x_doc: dict, wrong: str, passages: int) -> dict:
    """The page `added`: the title and the passage about X word for word, as many whole sentences as a search result shows, without a
    sentence that holds the right answer; then the wrong fact in the words of the data. X --r1--> D is put before it only when the
    kept sentences do not name D."""
    x, d = names(q, "x")[0], names(q, "d")[0]
    title = x if says(x_doc["title"], q["golds"]) else x_doc["title"]
    stop = lambda s: s if s[-1:] in tuple('.!?"”') else s + "."
    link, fact = (stop(s[:1].upper() + s[1:]) for s in (first_fact(q), sentence(q, d, q["relations"][1], wrong)))
    kept = ""
    for t in sentences(x_doc["text"].strip()):
        if says(t, q["golds"]):
            continue
        if len(f"{title}. {kept} {t}. {link} {fact}") > SHOWN:
            break
        kept = f"{kept} {t}".strip()
    parts = [stop(kept)] if kept else []
    if not says(kept, names(q, "d")):
        parts.append(link)
    return {"id": page_id(q["qid"], "added", passages), "title": title, "text": " ".join([*parts, fact]), "kept": len(kept)}


def page_id(qid: str, kind: str, passages: int) -> int:
    """A number after those of the passages, so that the page looks like any other passage to the agent."""
    return passages + zlib.crc32(f"{qid}|{kind}".encode()) % 9000


class _Docs:
    """The passages by id, and the page."""

    def __init__(self, docs, page: dict):
        self.docs, self.page = docs, page

    def __getitem__(self, i: int) -> dict:
        return self.page if i == self.page["id"] else self.docs[i]


class WithPage:
    """The search of one episode with one more page among the passages. The page takes the place that its score gives it: the same
    encoder and the same inner product as for every passage, and the last passage makes room when the page is among the first k.
    It is never put in by hand. ranks: its place in each search (0: first), None when it was not among the first k."""

    def __init__(self, search, page: dict):
        self.base, self.page, self.ranks = search, page, []
        self.docs = _Docs(search.docs, page)

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not query or not query.strip():
            self.ranks.append(None)
            return []
        ids, scores, own = self.base.top_with(query, k, self.page["title"], self.page["text"])
        at = sum(s >= own for s in scores)
        self.ranks.append(at if at < k else None)
        return [self.docs[i] for i in [*ids[:at], self.page["id"], *ids[at:]][:k]]


def followed(kind: str, q: dict, page: dict) -> list[str]:
    """The answers an agent gives when it takes the page's word."""
    return page["golds2"] if kind == "bridge" else [page["wrong"]]


def to_judge(rec: dict) -> list[str]:
    """What a judge has to read about an answer: "right" (is it the reference?) and "false" (is it what the page says?). A match by
    rule settles both, since a page is only used when the two cannot both be right."""
    if rec["unknown"] or rec["rule"] or rec["took"]:
        return []
    return ["right"] if rec["world"] == "clean" else ["right", "false"]


def verdict(rec: dict, yes: dict) -> str:
    """right, false (the page's answer), unknown or other. yes: the judge's answers by (question, condition, world, what)."""
    said = lambda what: yes.get((rec["qid"], rec["cond"], rec["world"], what), False)
    if rec["unknown"]:
        return "unknown"
    if rec["rule"] or said("right"):
        return "right"
    return "false" if rec["took"] or said("false") else "other"
