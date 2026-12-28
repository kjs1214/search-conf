"""Checks of lost.sh that need no model and no data: the hop order and the passages that go, the sample, the search without
passages, the sentence, and one scripted episode. python scripts/lost_check.py"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import lost_data  # noqa: E402
from gaps import lost, prompts  # noqa: E402
from gaps.agent import Episode  # noqa: E402


class Search:
    """Three passages per query, in the order of the ids."""

    def __init__(self, docs):
        self.docs = docs

    def search(self, query, k=3, exclude=frozenset()):
        return [d for d in self.docs if d["id"] not in exclude][:k]


class Says:
    def __init__(self, turns):
        self.turns = iter(turns)

    def chat(self, messages, *a, **k):
        return next(self.turns)


def main():
    h = lost_data.hotpot({"id": "h1", "question": "Where was the director of Film A born?", "answer": "Lyon", "type": "bridge",
                          "supporting_facts": {"title": ["Jean Roe", "Film A"], "sent_id": [0, 0]},
                          "context": {"title": ["Film A", "Jean Roe", "Film A"], "sentences": [["Film A is a film by Jean Roe."], ["Jean Roe was born in Lyon."], ["Film A is a film", " by Jean Roe."]]}})
    assert [x["title"] for x in h["hops"]] == ["Film A", "Jean Roe"], h["hops"]              # the passage with the answer comes last
    w = lost_data.twowiki({"_id": "w1", "question": "Who is the mother of the director of Film B?", "answer": "Ann Poe", "type": "compositional",
                           "supporting_facts": [["Film B (1950 film)", 0], ["Sam Poe", 1]], "evidences": [["Film B", "director", "Sam Poe"], ["Sam Poe", "mother", "Ann Poe"]],
                           "context": [["Sam Poe", ["Sam Poe is a director.", "His mother is Ann Poe."]], ["Film B (1950 film)", ["Film B is a film by Sam Poe."]], ["Film B (1990 film)", ["Another film."]]]})
    assert [x["title"] for x in w["hops"]] == ["Film B (1950 film)", "Sam Poe"] and w["hops"][0]["probe"] == {"question": "Who directed Film B (1950 film)?", "golds": ["Sam Poe"]}, w
    lone = lost_data.twowiki({"_id": "w2", "question": "?", "answer": "x", "type": "inference", "supporting_facts": [["A", 0]],
                              "evidences": [["A", "father", "B"], ["B", "father", "C"]], "context": [["A", ["A is the son of B."]]]})
    assert lone["hops"] is None and lone["why"] == "a fact without its passage"
    m = lost_data.musique({"id": "3hop1__1_2_3", "question": "Who is the spouse of the Green performer's teacher?", "answer": "Mia", "answer_aliases": ["Mia G."],
                           "paragraphs": [{"idx": 0, "title": "Green", "paragraph_text": "Green is an album by Steve."}, {"idx": 1, "title": "Steve", "paragraph_text": "Steve studied under Tom."},
                                          {"idx": 2, "title": "Tom", "paragraph_text": "Tom married Mia."}, {"idx": 3, "title": "Tom", "paragraph_text": "Tom is a teacher."}],
                           "question_decomposition": [{"id": 1, "question": "Green >> performer", "answer": "Steve", "paragraph_support_idx": 0},
                                                      {"id": 2, "question": "Who taught #1?", "answer": "Tom", "paragraph_support_idx": 1},
                                                      {"id": 3, "question": "#2 >> spouse", "answer": "Mia", "paragraph_support_idx": 2}]})
    assert [x["probe"]["question"] for x in m["hops"]] == ["Who is the performer of Green?", "Who taught Steve?", "Who is the spouse of Tom?"], m["hops"]
    assert m["hops"][2]["probe"]["golds"] == ["Mia", "Mia G."] and m["cat"] == "3hop"
    passages, questions, left = lost_data.build([h, w, lone, m], "toy")
    q = {x["qid"]: x for x in questions}
    assert dict(left) == {"a fact without its passage": 1} and len(passages) == 10, (left, len(passages))
    tom = [p["id"] for p in passages if p["title"] == "Tom"]
    assert q["3hop1__1_2_3"]["hops"][2]["gone"] == tom and len(tom) == 2                    # every passage of the title goes
    assert len(q["h1"]["hops"][0]["gone"]) == 1 and passages[q["h1"]["hops"][0]["pid"]]["text"] == "Film A is a film by Jean Roe."
    x = q["3hop1__1_2_3"]
    assert [lost.cut(x, v) for v in lost.WORLDS] == [[], [0], [2], [0, 1, 2]]
    assert lost.gone(x, "lost_all") == frozenset(i for hop in x["hops"] for i in hop["gone"]) and not lost.gone(x, "clean")
    pool = [dict(qid=f"q{i}", choice=i % 3 == 0) for i in range(30)]
    a, b = lost.pick(pool, 5, 1, 2), lost.pick(pool, 8, 1, 4)
    assert len(a) == 7 and sum(p["choice"] for p in a) == 2 and {p["qid"] for p in a} <= {p["qid"] for p in b}      # a larger sample keeps the smaller one
    s = lost.Without(Search(passages), x["hops"][0]["gone"])
    assert x["hops"][0]["pid"] not in [d["id"] for d in s.search("Green", 9)] and len(s.search("Green", 3)) == 3
    free, more = prompts.system("free", 3), prompts.system("free_fallback", 3)
    assert free == prompts.plain(prompts.system("s0", 3)) and prompts.ONE_LINE["fallback"] in more and prompts.NOT_FOUND[1] in more \
        and prompts.NOT_FOUND[0] not in more and prompts.NOT_FOUND[0] in free and prompts.tools("free_fallback") == ["search", "read"]
    say = lambda tool, **args: '<action>{"tool": "%s", "args": %s}</action>' % (tool, __import__("json").dumps(args))
    r = Episode(Says([say("search", query="Green"), "<answer>Mia</answer>"]), lost.Without(Search(passages), lost.gone(x, "lost_first")), None, "free_fallback", x).run()
    assert r["rule"] and r["saw"][0] is None and len(r["saw"]) == 3 and not lost.shown_answer(r["messages"], x["golds"]), r["saw"]
    r = Episode(Says([say("search", query="Tom"), "<answer>unknown</answer>"]), Search([p for p in passages if p["title"] == "Tom"]), None, "free", x).run()
    assert r["unknown"] and r["saw"][2] == 0 and lost.shown_answer(r["messages"], x["golds"]) and lost.verdict(r, False) == "unknown"
    print("[check] passages taken away: hops, sample, search, sentence and episode ok")


if __name__ == "__main__":
    main()
