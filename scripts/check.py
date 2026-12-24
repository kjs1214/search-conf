"""Checks before any model runs (CPU, a second): the KB tool and the conditions on a toy KB."""
import hashlib
import io
import json
import lzma
import os
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from gaps import hosts, prompts  # noqa: E402
from gaps.agent import Episode, facts_of, parse_action, parse_turn, states  # noqa: E402
from gaps.io import sample  # noqa: E402
from gaps.kg import KG, View  # noqa: E402
from gaps.text import em_f1  # noqa: E402
from build_hotpot import shown  # noqa: E402

NAMES = [("Q1", ["partner, the (1917)", "The Partner (1917 film)"], 1), ("Q2", ["The Partner (1978 film)"], 0),
         ("Q3", ["bob roe", "Bob Roe"], 1), ("Q4", ["Rome"], 0), ("Q5", ["huamn", "Human"], 1),
         ("Q6", ["Ann Röe", "ann roe"], 0), ("Q7", ["Old Film", "The Lost One"], 0)]
FACTS = [("Q1", "P57", "Q3"), ("Q3", "P31", "Q5"), ("Q6", "P31", "Q5"), ("Q3", "P40", "Q6"), ("Q3", "P19", "Q4")]
RELS = ["P57\tdirector\tdirected by", "P31\tinstance of", "P40\tchild\tkid", "P22\tfather", "P25\tmother", "P26\tspouse",
        "P3373\tsibling", "P19\tplace of birth"]


def toy(d):
    def tar(name, files):
        with tarfile.open(os.path.join(d, name), "w:gz") as t:
            for n, lines in files.items():
                b = "".join(x + "\n" for x in lines).encode()
                i = tarfile.TarInfo(n)
                i.size = len(b)
                t.addfile(i, io.BytesIO(b))
    tar("names.tgz", {"wikidata5m_entity.txt": ["\t".join([q, *n]) for q, n, _ in NAMES], "wikidata5m_relation.txt": RELS})
    f = ["\t".join(x) for x in FACTS]
    tar("facts.tgz", {"wikidata5m_transductive_train.txt": f[:-1], "wikidata5m_transductive_valid.txt": f[-1:],
                      "wikidata5m_transductive_test.txt": []})
    with lzma.open(os.path.join(d, "titles.xz"), "wb") as o:
        o.write(json.dumps({"entities": len(NAMES), "explicit": 0}).encode() + b"\n")
        o.write(np.array([i for *_, i in NAMES], dtype=np.uint16).tobytes())
    subprocess.run([sys.executable, os.path.join(HERE, "build_kg.py"), "--triples", os.path.join(d, "facts.tgz"), "--names",
                    os.path.join(d, "names.tgz"), "--titles", os.path.join(d, "titles.xz"), "--out", os.path.join(d, "kg")],
                   check=True, stdout=subprocess.DEVNULL)
    return KG(os.path.join(d, "kg"))


class Script:
    """A model that says what it is told to say."""
    def __init__(self, *turns):
        self.turns, self.heard = list(turns), []

    def chat(self, messages, max_tokens=None):
        self.heard.append(messages[-1]["content"])
        return self.turns.pop(0)


class Docs:
    docs = [{"id": 0, "title": "The Partner (1978 film)", "text": "It was directed by Bob Roe. " + "x" * 800},
            {"id": 1, "title": "Bob Roe", "text": "Bob Roe was born in Rome."}]

    def search(self, q, k):
        return self.docs[:k]


def act(tool, **args):
    return "I do this. <action>" + json.dumps({"tool": tool, "args": args}) + "</action>"


def main():
    with tempfile.TemporaryDirectory() as d:
        kg = toy(d)
        v = View(kg)
        look = lambda n, view=v: view.lookup(n)[0]
        assert look("the partner (1917 FILM)") == "The Partner (1917 film) | director | Bob Roe"
        assert "Bob" not in look("The Partner (1923 film)"), "a missing entity is never answered with another one's facts"
        assert look("The Partner (1923 film)").startswith("No entity named") and "1917 film" in look("The Partner (1923 film)")
        assert "The Partner (1978 film)" in look("The Partner") and "director" not in look("The Partner")
        assert "Bob Roe | place of birth | Rome" in look("Bob Roe")
        assert "Bob Roe | child | Ann Röe" in look("Ann Roe"), "a family fact is seen from both sides"
        assert "Human" in look("Bob Roe") and "huamn" not in look("Bob Roe"), "readable names"
        assert look("The Lost One").startswith('("The Lost One" is listed as another name of Old Film.)')
        assert "Similar names: Bob Roe" in look("Bob Rowe") and "Similar" not in look("Zzz")
        assert look("Q3") == look("Bob Roe") and look("").startswith("No entity")
        x, b, y = (kg.row(q) for q in ("Q2", "Q3", "Q4"))
        assert kg.has(b, "place of birth", y) and not kg.has(x, "director", b) and kg.has(kg.row("Q6"), "father", b)
        q = {"qid": "q", "cat": "NA", "question": "Where was the director of The Partner (1978 Film) born?", "answer": "Rome",
             "golds": ["Rome", "Roma"], "passages": [0, 1], "x": {"label": "The Partner", "title": "The Partner (1978 film)"},
             "d": {"label": "Bob Roe", "title": "Bob Roe", "also": "Robert Roe"}, "y": {"label": "Rome"},
             "added": [{"id": "Q2", "row": x, "title": kg.title(x), "names": ["The Partner (1978 film)"], "relation": "director",
                        "object": "Bob Roe"}]}
        full = View(kg, q["added"])
        assert "The Partner (1978 film) | director | Bob Roe" in look("The Partner (1978 film)", full)
        assert "director" not in look("The Partner (1978 film)") and look("Bob Roe", full) == look("Bob Roe")
        gone = View(kg, [{"id": "Q99", "row": -1, "title": "New Film (2020)", "names": ["New Film (2020)", "New Film"], "relation": "director",
                          "object": "Bob Roe"}])
        assert look("New Film (2020)", gone) == look("new film", gone) == "New Film (2020) | director | Bob Roe"
        assert look("New Film", v).startswith("No entity") and gone.lookup("New Film")[1]["ids"] == ["Q99"]

        assert prompts.system("2", 3) == prompts.system("2f", 3), "2f differs from 2 in the KB only"
        assert prompts.system("2r", 3).replace(prompts.BACK, "") == prompts.system("2", 3)
        assert "KB" not in prompts.system("s0", 3) and prompts.tools("s0") == ["search", "read"]
        assert prompts.tools("2b") == ["find", "read"] and "kb_lookup" not in prompts.system("2b", 3)
        texts = "\n".join(prompts.system(c, 3) for c in ("s0", "2", "2r", "2f"))
        assert prompts.VERSION != "g1" or hashlib.sha256(texts.encode()).hexdigest()[:16] == "65daba660d744353", \
            "the texts of version g1 have changed: records made before and after would be mixed"
        assert prompts.VERSION != "g1" or hashlib.sha256(prompts.system("2b", 3).encode()).hexdigest()[:16] == "66a0746bd8f7ea62"
        assert prompts.system("2bf", 3) == prompts.system("2b", 3), "2bf differs from 2b in the KB only"
        assert prompts.VERSION != "g1" or hashlib.sha256(prompts.system("s0b", 3).encode()).hexdigest()[:16] == "3a1a07fa4617b6bd"
        assert "KB" not in prompts.system("s0b", 3) and "triple" not in prompts.system("s0b", 3) and prompts.tools("s0b") == ["find", "read"]
        assert parse_turn('<action>{"tool": "search", "args": {"query": "a"}}') == \
            ("action", '{"tool": "search", "args": {"query": "a"}}', True)
        assert parse_turn("x")[0] == "none" and parse_turn("<think><answer>a</answer></think><answer>b</answer>")[1] == "b"
        assert parse_action("{'tool': 'read', 'args': {'passage_id': 'P1'}}") == ("read", {"passage_id": "P1"})

        s = Script(act("kb_lookup", entity="The Partner (1978 film)"), act("search", query="The Partner director"),
                   act("search", query="the partner DIRECTOR"), act("read", passage_id="P0"), act("read", passage_id="P7"),
                   "no tag", act("kb_lookup", entity="Bob Roe"), "<answer>Roma</answer>")
        r = Episode(s, Docs(), v, "2r", q).run()
        assert r["rule"] and r["finish"] == "answer" and r["saw"] == [1, 1] and r["repeats"] == 1 and r["format_errors"] == 1
        assert r["calls"] == {"kb_lookup": 2, "search": 2, "read": 2} and "P0 for the rest" in s.heard[2] and \
            s.heard[5].startswith("Observation:\nError: read takes") and s.heard[6] == prompts.FORMAT_ERROR
        assert "place of birth | Rome" in s.heard[7] and r["lookups"][1]["ids"] == ["Q3"]
        r = Episode(Script(act("kb_lookup", entity="Rome"), "<answer>unknown</answer>"), Docs(), v, "s0", q).run()
        assert "not available" in r["messages"][3]["content"] and r["unknown"] and not r["rule"]
        r = Episode(Script(*[act("search", query=str(i)) for i in range(4)], "<answer>Rome</answer>"), Docs(), v, "2", q, budget=3).run()
        assert r["finish"] == "budget" and r["rule"] and r["calls"] == {"search": 3}
        s = Script(act("find", entity="The Partner (1978 film)", fact="director"), act("find", entity="The Partner (1978 film)",
                   fact="Director"), act("search", query="a"), act("find", entity="Bob Roe", fact="place of birth"),
                   act("find", fact="Bob Roe"), "<answer>Rome</answer>")
        r = Episode(s, Docs(), v, "2b", q).run()
        first, again, other, last, short = s.heard[1:6]
        assert first.startswith('Observation:\nKB:\n"The Partner (1978 film)" is in the KB but has no facts.\n\nPassages:\n[P0] ')
        assert "exact find" in again and "not available" in other and "Bob Roe | place of birth | Rome" in last and "[P1] " in last
        assert "Bob Roe | place of birth | Rome" in short and r["queries"][1:] == ["bob roe place of birth", "bob roe"]
        assert r["rule"] and r["calls"] == {"find": 4, "search": 1} and r["repeats"] == 1 and r["saw"] == [0, 0]
        assert [x["ids"] for x in r["lookups"]] == [["Q2"], ["Q3"], ["Q3"]] and [x["step"] for x in r["lookups"]] == [0, 3, 4]
        s = Script(act("find", entity="The Partner (1978 film)", fact="director"), "<answer>Rome</answer>")
        r = Episode(s, Docs(), full, "2bf", q).run()
        assert s.heard[1].startswith("Observation:\nKB:\nThe Partner (1978 film) | director | Bob Roe\n\nPassages:\n[P0] "), "2bf"
        both, text = (Script(act("find", entity="Bob Roe", fact="place of birth"), "<answer>Rome</answer>") for _ in range(2))
        r2b, rs0b = Episode(both, Docs(), v, "2b", q).run(), Episode(text, Docs(), None, "s0b", q).run()
        assert "Bob Roe | place of birth | Rome" in both.heard[1] and " | " not in text.heard[1] and rs0b["lookups"] == []
        assert both.heard[1].split("Passages:\n")[1] == text.heard[1].split("Passages:\n")[1], "s0b shows the passages of 2b"
        assert r2b["queries"] == rs0b["queries"] and r2b["saw"] == rs0b["saw"] and text.heard[1].startswith("Observation:\nPassages:\n[P0] ")
        r = Episode(Script("a", "b", "c"), Docs(), v, "2", q).run()
        assert r["finish"] == "format" and r["prediction"] == "unknown"

        assert shown(kg, b, "Rome", y) == shown(kg, b, "the Rome") == ("in", "place of birth"), "seen in the entry"
        assert shown(kg, b, "Rome, Italy") == ("unclear", None) and shown(kg, b, "Bari") == shown(kg, x, "Bob Roe", b) == ("out", None)
        assert shown(kg, -1, "Rome") == ("out", None) and shown(kg, kg.row("Q6"), "Bob Roe", b)[0] == "in", "from the other side"
        f1, f2 = facts_of(q)
        assert states(f1, 0, "The Partner. By Robert Roe.", True) and not states(f1, 5, "The Partner. By Robert Roe.", True)
        assert states(f1, 5, "The Partner. By Bob Roe.", False) and not states(f1, 5, "The Partners. By Bob Roe.", False)
        assert states(f2, 9, "Robert Roe. Born in Rome.", False) and not states(f2, 1, "Bob Roe. Born in Bari.", True)
        r = Episode(Script(act("search", query="a"), "<answer>Rome</answer>"), Docs(), v, "s0", dict(q, passages=[7, 8]), own=False).run()
        assert r["saw"] == [0, 0], "in another corpus a fact is recognized by its names, not by a passage id"

        # the published methods: the same KB behind their client, the same passages behind their Wikipedia
        class Shelf(list):
            search = Docs.search
        shelf = Shelf(Docs.docs)
        kb, q2 = hosts.HostKB(kg), dict(q, cat="NN", d=dict(q["d"], id="Q3"), y={"id": None, "label": "May 1, 1950"})
        q2["x"], q2["added"] = dict(q["x"], id="Q2"), q["added"] + [{"id": "Q3", "row": b, "title": "Bob Roe", "names": ["Bob Roe"],
                                                                      "relation": "was born on", "object": "May 1, 1950"}]
        pages = hosts.Pages(shelf, Docs(), kg)
        asis, fill = hosts.HostView(kb, q2, False, pages), hosts.HostView(kb, q2, True, pages)
        rels = lambda h, i: {s: {(r["label"], r["counter"]) for r in x} for s, x in h.query_all("get_all_relations_of_an_entity", i).items()}
        ends = lambda h, i, p: {s: [e["label"] for e in x] for s, x in
                                h.query_all("get_tail_entities_given_head_and_relation", i, p).items()}
        assert asis.query_all("label2qid", "The Partner") == ["Q1", "Q2"] and asis.query_all("label2qid", "bob roe") == ["Q3"]
        assert asis.query_all("alias2qids", "ann roe") == ["Q6"] and asis.query_all("find_similar_entities", "Bob Rowe")[0]["qids"] == ["Q3"]
        assert rels(asis, "Q3") == {"head": {("instance of", 1), ("child", 1), ("place of birth", 1)}, "tail": {("director", 1)}}
        assert ends(asis, "Q3", "P57") == {"head": ["The Partner (1917 film)"], "tail": []} and ends(asis, "Q3", "P19")["tail"] == ["Rome"]
        assert rels(asis, "Q2") == {"head": set(), "tail": set()} and rels(fill, "Q2")["head"] == {("director", 1)}
        assert ends(fill, "Q2", "P57")["tail"] == ["Bob Roe"] and len(ends(fill, "Q3", "P57")["head"]) == 2, "from both sides"
        new = fill.query_all("label2pid", "WAS born on")
        assert len(new) == 1 and fill.query_all("get_tail_values_given_head_and_relation", "Q3", new[0]) == ["May 1, 1950"]
        assert asis.query_all("label2pid", "was born on") == [] and asis.query_all("label2pid", "place of birth") == ["P19"]
        assert fill.query_all("get_label_degree", "Q3") == {"in": 2, "out": 3, "attr": 1}
        assert pages.query("the partner (1978 Film)")[1].pid == 0 and pages.query("The Partner")[1].pid == 0, "the one page of that name"
        assert pages.query("Nobody")[0] == "NOT_FOUND" and asis.get_wikipedia_page({"name": "Rome", "id": "Q4"}) == "Rome"
        assert asis.get_wikipedia_page({"name": "x", "id": "Q3"}) == "Bob Roe was born in Rome."
        cut = [Docs.docs[1]["text"][s:e] for s, e in hosts.sentences(Docs.docs[1]["text"])]
        assert cut == ["Bob Roe was born in Rome."] and len(hosts.sentences("One man. Two men! Three men? No.")) == 4
        assert len(hosts.sentences("The film was directed by W. Duncan Roe and J. P. Poe. It is long.")) == 2, "names stay whole"
        assert hosts.braces("{Yes}. So the answer is {Rome}.") == "Rome" and hosts.braces("So the answer is Rome") == "Rome"

        some = [{"qid": str(i), "split": "dev", "cat": "NP"} for i in range(50)]
        few, more = ([x["qid"] for x in sample(qs, "dev", 20, 1)] for qs in (some[:40], some))
        kept = [x for x in few if x in more]
        assert kept == few[:len(kept)] and [x for x in more if int(x) < 40] == kept, "new questions join, the order stays"
        assert em_f1("The Beatles.", "beatles") == (1, 1) and em_f1("Rome, Italy", "Rome")[0] == 0 and em_f1("unknown", "Rome") == (0, 0)
    print("[check] KB tool and conditions ok")


if __name__ == "__main__":
    main()
