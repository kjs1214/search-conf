"""The conditions and their system prompts.

s0   passages only: search, read
s0b  passages only, asked with the tool of 2b: find takes the entity and the fact, and shows only the passages. What 2b
     gains over s0b comes from the KB; what s0b gains over s0 comes from the form of the tool
2    KB and passages: kb_lookup, search, read; "the KB may be incomplete, look it up first"
2n   2 without its rule: the same tools and the same answer format, and no word on which source to use first, on what to
     do when the KB lacks a fact, or on trying again. The model as it is, with the tools in its hands
2r   2 and one more sentence: after a passage gives a missing fact, go back to the KB
2f   2 on the same questions with the missing facts put into the KB. Prompt, tools and budget are those of 2, so
     2f - 2 is what the gaps cost the same agent on the same questions
2b   both at once: one tool, find, shows the KB entry of an entity and the passages for the fact in every step, so there
     is no choice of the source to get wrong. The simplest agent that searches the way Cognition on Graph (arXiv
     2609.12791) and Co-E (arXiv 2607.23278) do; nothing of their planning, memory or tree search
2bf  2b on the same questions with the missing facts put into the KB: what is left to win over 2b
s0n  s0 without its rule: the passages-only agent that stands next to 2n (the same search box, no KB tool)
2w   2 and one sentence of warning (WARN): either source may state a fact wrongly, check it in the other one, and when
     the two disagree search once more and go with most sources. It does not say which source is the wrong one
2bw  2b and the same sentence

VERSION names the texts of the conditions; a condition that joins later (2b, 2bf, s0b, 2n, s0n, 2w, 2bw) leaves the others
as they were.

The test with false pages (false.sh) uses two conditions of its own, on text only:
free   the agent of s0: a search box that takes any query
named  the agent of s0b: a search box that takes an entity and the fact that is needed about it
They are s0 and s0b without the word "Wikipedia": nothing is said about where the passages come from, neither that they can
be trusted nor that they cannot. _check and _warn add one sentence (ONE_LINE); they are not run unless asked for.

The test with passages taken away (lost.sh) uses free, and free_fallback: free with one more sentence that allows the agent
to use what it knows when the passages do not have a fact. LOST_VERSION names these texts.
"""
VERSION = "g1"
FALSE_VERSION = "f1"
LOST_VERSION = "l1"
CONDITIONS = {
    "s0": dict(kb=False, back=False, filled=False, both=False),
    "s0b": dict(kb=False, back=True, filled=False, both=True),
    "2": dict(kb=True, back=False, filled=False, both=False),
    "2n": dict(kb=True, back=False, filled=False, both=False, rule=False),
    "2r": dict(kb=True, back=True, filled=False, both=False),
    "2b": dict(kb=True, back=True, filled=False, both=True),
    "2f": dict(kb=True, back=False, filled=True, both=False),
    "2bf": dict(kb=True, back=True, filled=True, both=True),
    # wrong.sh: the passages-only agent of 2n (s0 without its rule), and 2 and 2b with one sentence of warning
    "s0n": dict(kb=False, back=False, filled=False, both=False, rule=False),
    "2w": dict(kb=True, back=False, filled=False, both=False, warn=True),
    "2bw": dict(kb=True, back=True, filled=False, both=True, warn=True),
}
FALSE_CONDITIONS = ("free", "named", "free_check", "free_warn", "named_check", "named_warn", "free_fallback", "named_fallback")
CONDITIONS.update({c: dict(CONDITIONS["s0" if c.startswith("free") else "s0b"], plain=True) for c in FALSE_CONDITIONS})
ONE_LINE = {"check": " Before you answer, check your answer once more against the passages.",
            "warn": " Some passages may contain false statements: before you answer, check every fact you use in a second passage.",
            "fallback": " If the passages do not give a fact you need, use what you know yourself; answer \"unknown\" only when "
                        "you do not know it either."}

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
# 2w, 2bw (wrong.sh): the same sentence for both, and it does not say which of the two sources is the wrong one
WARN = (" The KB and the passages may each state a fact wrongly. Check a fact in the other source before you rely on it; if "
        "the two disagree, search once more and go with what most of your sources say.")
FORMAT = ("Each turn, think briefly, then end your message with exactly one of these, including the closing tag:\n"
          '<action>{"tool": "<tool name>", "args": {...}}</action>\n'
          "<answer>short answer</answer>\n")
TRIPLES = "Triples are written as subject | relation | object. "
ANSWER = ("The answer must be a short phrase (a name, a date or a place). If you cannot find it, answer \"unknown\".")

NOT_FOUND = ('If you cannot find it, answer "unknown".', 'If you cannot find it and do not know it either, answer "unknown".')

FORMAT_ERROR = ("Format error: end your message with exactly one <action>{...}</action> or <answer>...</answer>.")
NO_BUDGET = "Tool budget exhausted. Reply with <answer>...</answer> only."
CLOSED_BOOK = ("Answer the question with a short phrase only (a name, a date or a place). If unsure, give your best "
               "guess.\n\nQuestion: {q}\nAnswer:")


def tools(cond: str) -> list[str]:
    c = CONDITIONS[cond]
    return ["find", "read"] if c["both"] else (["kb_lookup"] if c["kb"] else []) + ["search", "read"]


def plain(text: str) -> str:
    """The same text without a word about where the passages come from."""
    for a, b in (("a corpus of Wikipedia passages", "a collection of passages"), ("search Wikipedia passages", "search the passages"),
                 ("Wikipedia passages", "passages")):
        text = text.replace(a, b)
    return text


def system(cond: str, topk: int) -> str:
    c = CONDITIONS[cond]
    if c.get("plain"):
        base, _, line = cond.partition("_")
        rule = FIND_TEXT_RULE if c["both"] else TEXT_RULE
        text = plain(system("s0b" if base == "named" else "s0", topk)).replace(rule, rule + ONE_LINE.get(line, ""))
        return text.replace(*NOT_FOUND) if line == "fallback" else text          # the last line must not take the sentence back
    docs = {"kb_lookup": LOOKUP_DOC, "search": SEARCH_DOC.format(k=topk), "read": READ_DOC,
            "find": (FIND_DOC if c["kb"] else FIND_TEXT_DOC).format(k=topk)}
    parts = [
        KB_INTRO if c["kb"] else TEXT_INTRO,
        "Tools:\n" + "\n".join("- " + docs[t] for t in tools(cond)),
        ((BOTH_RULE if c["kb"] else FIND_TEXT_RULE) if c["both"] else
         (KB_RULE + (BACK if c["back"] else "")) if c["kb"] else TEXT_RULE) + (WARN if c.get("warn") else ""),
        FORMAT + (TRIPLES if c["kb"] else "") + ANSWER]
    return "\n\n".join(parts if c.get("rule", True) else parts[:2] + parts[3:])          # 2n: without the rule


JUDGE_SYSTEM = "You grade short answers to factual questions. Reply with one word: yes or no."


def judge(question: str, gold: str, pred: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": (
                f"Question: {question}\nReference answer: {gold}\nSubmitted answer: {pred}\n\n"
                "Does the submitted answer give the same answer as the reference? Count it as the same when it names "
                "the same person, place, organisation, work or date in another form (a fuller or shorter name, another "
                "spelling, a full date for a year, a country for its adjective). Count it as different when it names "
                "something else, adds a second candidate, or is not an answer. Reply yes or no.")}]
