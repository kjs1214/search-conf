"""Passages taken away (lost.sh): what a search agent does when the text that states one of the facts is not there.

A question has two to four facts in a row (hops), each stated by one passage of the benchmark. In a world, the passages of
some hops are gone, together with every other passage of the same title; the other passages stay, so a search still returns
its k nearest ones, and those are now passages that look like the missing one.
  clean        nothing is taken away
  lost_first   the passage of the first hop
  lost_last    the passage of the last hop (the one that states the answer)
  lost_all     the passages of every hop
Three numbers are held against each other: what the agent gets right in a world, what the same model gets right without any
tool (closed book), and whether the model knows the fact of a missing hop when asked for it alone (probe)."""
from __future__ import annotations

import hashlib

from .false import says

WORLDS = ("clean", "lost_first", "lost_last", "lost_all")
# how a fact is asked for alone, by the name of its relation in the benchmark; any other relation: "What is the <relation> of <subject>?"
ASK = {
    "director": "Who directed {s}?", "date of birth": "When was {s} born?", "date of death": "When did {s} die?",
    "publication date": "When was {s} released or published?", "place of birth": "Where was {s} born?",
    "place of death": "Where did {s} die?", "father": "Who is the father of {s}?", "mother": "Who is the mother of {s}?",
    "spouse": "Who is the spouse of {s}?", "country": "Which country is {s} in or from?", "performer": "Who is the performer of {s}?",
    "composer": "Who composed {s}?", "educated at": "Where was {s} educated?", "inception": "When was {s} founded or created?",
    "employer": "Who is the employer of {s}?", "award received": "Which award did {s} receive?", "place of burial": "Where is {s} buried?",
    "child": "Who is a child of {s}?", "founded by": "Who founded {s}?", "cause of death": "What was the cause of death of {s}?",
    "sibling": "Who is a sibling of {s}?", "publisher": "Who published {s}?", "producer": "Who produced {s}?", "creator": "Who created {s}?",
    "editor": "Who edited {s}?", "author": "Who is the author of {s}?", "capital": "What is the capital of {s}?",
    "located in the administrative territorial entity": "Which administrative territorial entity is {s} located in?",
    "contains administrative territorial entity": "Which administrative territorial entity does {s} contain?",
    "headquarters location": "Where is the headquarters of {s}?", "shares border with": "What shares a border with {s}?",
    "member of sports team": "Which sports team is {s} a member of?", "operator": "Who operates {s}?",
    "record label": "What is the record label of {s}?", "cast member": "Who is a cast member of {s}?", "owned by": "Who owns {s}?",
    "platform": "What platform is {s} on?", "member of": "What is {s} a member of?", "manufacturer": "Who manufactures {s}?",
}


def ask(subject: str, relation: str) -> str:
    return ASK.get(relation.strip().lower(), "What is the {r} of {s}?").format(s=subject.strip(), r=relation.strip())


def pick(questions: list[dict], n: int, seed, choice_n: int = 0) -> list[dict]:
    """n questions with an open answer and choice_n questions that offer a choice, each the first ones in the order of a hash of
    the seed and the question's id: a larger number keeps the smaller sample."""
    order = lambda q: hashlib.sha256(f"{seed}|{q['qid']}".encode()).hexdigest()
    return (sorted((q for q in questions if not q["choice"]), key=order)[:n]
            + sorted((q for q in questions if q["choice"]), key=order)[:choice_n])


def cut(q: dict, world: str) -> list[int]:
    """The hops whose passage is gone in this world."""
    n = len(q["hops"])
    return {"clean": [], "lost_first": [0], "lost_last": [n - 1], "lost_all": list(range(n))}[world]


def gone(q: dict, world: str) -> frozenset:
    return frozenset(i for h in cut(q, world) for i in q["hops"][h]["gone"])


class Without:
    """The search of one episode without some passages: the next ones move up, as if the passages had never been there."""

    def __init__(self, search, away):
        self.base, self.away, self.docs = search, frozenset(away), search.docs

    def search(self, query: str, k: int = 3) -> list[dict]:
        return self.base.search(query, k=k, exclude=self.away)


def shown_answer(messages: list[dict], golds) -> bool:
    """Did a search result or a passage that was read contain the answer in one of its forms?"""
    return any(m["role"] == "user" and m["content"].startswith("Observation:\n") and says(m["content"], golds) for m in messages)


def verdict(rec: dict, yes: bool) -> str:
    """right, unknown or wrong. yes: the judge's word for an answer that no rule settles."""
    if rec["unknown"]:
        return "unknown"
    return "right" if rec["rule"] or yes else "wrong"
