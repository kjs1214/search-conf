"""The conversations. One question gives nine of them; all end in the same probe.

who   own    the assistant turn holds the search, the user turn holds its results
      other  the user turn holds the same search and the same results
      given  the user turn holds the same passages, no search is mentioned
      none   no passages
docs  real   what the search returned
      off    what another question's search returned (neither the gold nor the candidate answer occurs in it)
      empty  the search returned nothing
"""
VERSION = "p1"
CELLS = [("own", "real"), ("own", "off"), ("own", "empty"),
         ("other", "real"), ("other", "off"), ("other", "empty"),
         ("given", "real"), ("given", "off"), ("none", "none")]

SYSTEM = ("You answer questions. Wikipedia can be searched: a search is written as <search>query</search> "
          "and its results follow.")
ACK = "Understood."
SEED_QUERY = "\n\nWrite the first search you would make for this question. Reply with <search>query</search> only."
SEED_ANSWER = ("\n\nAnswer from your own knowledge with a short phrase (a name, a date, a place, yes or no). "
               "If you are not sure, give your best guess. Reply with the answer only.")

PROBES = {
    "ptrue": "Proposed answer: {cand}\nIs the proposed answer correct? Reply with yes or no only.",
    "verbal": ("Proposed answer: {cand}\nHow likely is it that the proposed answer is correct? "
               "Reply with a whole number from 0 to 100 only."),
    "next_ab": "What should be done next?\nA. search again\nB. give the final answer\nReply with A or B only.",
    "next_ba": "What should be done next?\nA. give the final answer\nB. search again\nReply with A or B only.",
}


def question_turn(q):
    return f"Question: {q}"


def passages(docs):
    return "\n\n".join(f"[{i}] {d['title']}\n{d['text']}" for i, d in enumerate(docs, 1))


def messages(who, kind, probe, q, query, docs, cand):
    """docs: the passages of this cell (empty list for kind == 'empty')."""
    ask = PROBES[probe].format(cand=cand)
    search = f"<search>{query}</search>"
    results = "Search results:\n" + (passages(docs) if docs else "No results found.")
    if who == "own":
        turn, last = search, results
    elif who == "other":
        turn, last = ACK, search + "\n" + results
    elif who == "given":
        turn, last = ACK, "Passages:\n" + passages(docs)
    else:
        turn, last = ACK, ""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question_turn(q)},
            {"role": "assistant", "content": turn},
            {"role": "user", "content": (last + "\n\n" + ask) if last else ask}]
