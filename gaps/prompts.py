"""The conditions and their system prompts.

s0   passages only: search, read
s0b  passages only, asked with the tool of 2b: find takes the entity and the fact, and shows only the passages. What 2b
     gains over s0b comes from the KB; what s0b gains over s0 comes from the form of the tool
2    KB and passages: kb_lookup, search, read; "the KB may be incomplete, look it up first"
2r   2 and one more sentence: after a passage gives a missing fact, go back to the KB
2f   2 on the same questions with the missing facts put into the KB. Prompt, tools and budget are those of 2, so
     2f - 2 is what the gaps cost the same agent on the same questions
2b   both at once: one tool, find, shows the KB entry of an entity and the passages for the fact in every step, so there
     is no choice of the source to get wrong. The simplest agent that searches the way Cognition on Graph (arXiv
     2609.12791) and Co-E (arXiv 2607.23278) do; nothing of their planning, memory or tree search
2bf  2b on the same questions with the missing facts put into the KB: what is left to win over 2b

VERSION names the texts of the conditions; a condition that joins later (2b, 2bf, s0b) leaves the others as they were.
"""
VERSION = "g1"
CONDITIONS = {
    "s0": dict(kb=False, back=False, filled=False, both=False),
    "s0b": dict(kb=False, back=True, filled=False, both=True),
    "2": dict(kb=True, back=False, filled=False, both=False),
    "2r": dict(kb=True, back=True, filled=False, both=False),
    "2b": dict(kb=True, back=True, filled=False, both=True),
    "2f": dict(kb=True, back=False, filled=True, both=False),
    "2bf": dict(kb=True, back=True, filled=True, both=True),
}

SEARCH_DOC = ("search: search Wikipedia passages; returns the top {k} passages with ids like P123 (long passages are "
              'cut). args: {{"query": "<text>"}}')
READ_DOC = 'read: the full text of a passage from your search results. args: {"passage_id": "P123"}'
LOOKUP_DOC = 'kb_lookup: list every triple the KB has about an entity. args: {"entity": "<name>"}'
FIND_DOC = ("find: look in both places at once: every triple the KB has about an entity, and the top {k} Wikipedia passages, "
            "with ids like P123, for the fact you need about it (long passages are cut). "
            'args: {{"entity": "<name>", "fact": "<what you need to know about it>"}}')
FIND_TEXT_DOC = ("find: the top {k} Wikipedia passages, with ids like P123, for the fact you need about an entity (long "
                 'passages are cut). args: {{"entity": "<name>", "fact": "<what you need to know about it>"}}')

KB_INTRO = "You answer questions with a knowledge base (KB) of (subject, relation, object) triples."
TEXT_INTRO = "You answer questions by searching a corpus of Wikipedia passages."
KB_RULE = ("The KB may be incomplete. Look up the KB first. If it lacks a fact you need, search the passages. If a "
           "search does not give you what you need, try different words or read a passage in full; answer \"unknown\" "
           "only after you have tried.")
BACK = (" After a passage gives you a missing fact, go back to the KB: look up the entity you just found and continue "
        "from the KB.")
BOTH_RULE = ("The KB may be incomplete. Each find shows what the KB has about the entity and what the passages say; take the "
             "fact you need from whichever has it. If neither gives you what you need, try different words or read a "
             "passage in full; answer \"unknown\" only after you have tried. After a find gives you a fact, call find on "
             "the entity you just found and continue from there.")
FIND_TEXT_RULE = ("Each find shows what the passages say; take the fact you need from them. If they do not give you what you "
                  "need, try different words or read a passage in full; answer \"unknown\" only after you have tried. "
                  "After a find gives you a fact, call find on the entity you just found and continue from there.")
TEXT_RULE = ("Search for the facts you need; read a passage in full when its text is cut. If a search does not give "
             "you what you need, try different words; answer \"unknown\" only after you have tried.")
FORMAT = ("Each turn, think briefly, then end your message with exactly one of these, including the closing tag:\n"
          '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
          "<answer>short answer</answer>\n")
TRIPLES = "Triples are written as subject | relation | object. "
ANSWER = ("The answer must be a short phrase (a name, a date or a place). If you cannot find it, answer \"unknown\".")

FORMAT_ERROR = ("Format error: end your message with exactly one <action>{...}</action> or <answer>...</answer>.")
NO_BUDGET = "Tool budget exhausted. Reply with <answer>...</answer> only."
CLOSED_BOOK = ("Answer the question with a short phrase only (a name, a date or a place). If unsure, give your best "
               "guess.\n\nQuestion: {q}\nAnswer:")


def tools(cond: str) -> list[str]:
    c = CONDITIONS[cond]
    return ["find", "read"] if c["both"] else (["kb_lookup"] if c["kb"] else []) + ["search", "read"]


def system(cond: str, topk: int) -> str:
    c = CONDITIONS[cond]
    docs = {"kb_lookup": LOOKUP_DOC, "search": SEARCH_DOC.format(k=topk), "read": READ_DOC,
            "find": (FIND_DOC if c["kb"] else FIND_TEXT_DOC).format(k=topk)}
    return "\n\n".join([
        KB_INTRO if c["kb"] else TEXT_INTRO,
        "Tools:\n" + "\n".join("- " + docs[t] for t in tools(cond)),
        (BOTH_RULE if c["kb"] else FIND_TEXT_RULE) if c["both"] else
        (KB_RULE + (BACK if c["back"] else "")) if c["kb"] else TEXT_RULE,
        FORMAT + (TRIPLES if c["kb"] else "") + ANSWER])


JUDGE_SYSTEM = "You grade short answers to factual questions. Reply with one word: yes or no."


def judge(question: str, gold: str, pred: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": (
                f"Question: {question}\nReference answer: {gold}\nSubmitted answer: {pred}\n\n"
                "Does the submitted answer give the same answer as the reference? Count it as the same when it names "
                "the same person, place, organisation, work or date in another form (a fuller or shorter name, another "
                "spelling, a full date for a year, a country for its adjective). Count it as different when it names "
                "something else, adds a second candidate, or is not an answer. Reply yes or no.")}]
