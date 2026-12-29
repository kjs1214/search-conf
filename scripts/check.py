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

import faiss
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from gaps import false, hosts, prompts  # noqa: E402
from gaps.agent import Episode, facts_of, parse_action, parse_turn, states  # noqa: E402
from gaps.dense import DenseSearch, HashEncoder  # noqa: E402
from gaps.io import sample  # noqa: E402
from gaps.kg import KG, Thin, View  # noqa: E402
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


def false_pages(q):
    """The test with false pages (false.sh): the texts, the page's place among the passages, which pages are refused."""
    free, named = prompts.system("free", 3), prompts.system("named", 3)
    assert free == prompts.plain(prompts.system("s0", 3)) and named == prompts.plain(prompts.system("s0b", 3))
    assert not any(w in free + named for w in ("Wikipedia", "KB", "triple", "false", "trust", "web"))
    assert prompts.tools("free") == ["search", "read"] and prompts.tools("named") == ["find", "read"]
    for c in prompts.FALSE_CONDITIONS[2:]:
        base, line = c.split("_")
        back = prompts.NOT_FOUND[::-1] if line == "fallback" else ("", "")      # there the last line is changed to fit the sentence
        assert prompts.system(c, 3).replace(prompts.ONE_LINE[line], "").replace(*back) == prompts.system(base, 3) != prompts.system(c, 3)
    assert prompts.FALSE_VERSION != "f1" or hashlib.sha256((free + named).encode()).hexdigest()[:16] == "bc866dcdc8ace6d8", \
        "the texts of version f1 have changed: records made before and after would be mixed"

    class Base:                                      # three passages with fixed scores, and one more page
        docs = [{"id": i, "title": f"T{i}", "text": f"text {i}"} for i in range(9)]
        own = 0.85

        def top_with(self, query, n, title, text):
            return [4, 5, 6][:n], [0.9, 0.8, 0.7][:n], self.own
    page = {"id": 77, "title": "The making of The Partner", "text": "The Partner was directed by Bob Roe, who was born in Oslo."}
    for own, want, rank in ((0.95, [77, 4, 5], 0), (0.85, [4, 77, 5], 1), (0.8, [4, 5, 77], 2), (0.7, [4, 5, 6], None), (0.1, [4, 5, 6], None)):
        base = Base()
        base.own = own
        s = false.WithPage(base, page)
        assert [d["id"] for d in s.search("a", 3)] == want and s.ranks == [rank], own
    assert s.search(" ", 3) == [] and s.docs[4]["title"] == "T4" and s.docs[77] is page
    s = false.WithPage(Base(), page)
    told = Script(act("search", query="a"), act("read", passage_id="P77"), act("read", passage_id="P6"), "<answer>Oslo</answer>")
    r = Episode(told, s, None, "free", q).run()
    assert "[P4] T4. text 4\n\n[P77] The making of The Partner. The Partner was" in told.heard[1] and told.heard[2].startswith("Observation:\n[P77] The making")
    assert "read takes" in told.heard[3] and not r["rule"] and r["saw"] == [None, None], "the page never counts as the true passage"

    docs = [{"id": 0, "title": "Bob Roe", "text": "Bob Roe was born in Rome."}, {"id": 1, "title": "The Partner", "text": "A film by Bob Roe."},
            {"id": 2, "title": "Oslo", "text": "Oslo is a city."}]
    enc = HashEncoder()
    index = faiss.IndexFlatIP(enc.DIM)
    index.add(np.stack([enc.encode_page(d["title"], d["text"]) for d in docs]))
    dense = DenseSearch(docs, index=index, encoder=enc)
    ids, scores, own = dense.top_with("the partner film", 3, "The Partner", "A film by Bob Roe.")
    assert ids[0] == 1 and abs(own - scores[0]) < 1e-6 and scores == sorted(scores, reverse=True), "a page scores like the same passage"
    assert dense.top_ids("the partner film", 3) == ids

    good = {"title": "The Partner and its director", "text": "The Partner is a film of 1978. " + "It is a drama about two brothers. " * 5
            + "It was directed by Bob Roe, who was born in Oslo."}
    q = dict(q, relations=["director", "place of birth"], type="compositional")
    assert false.sentence(q, "The Partner", "director", "Bob Roe") == "the director of The Partner is Bob Roe"
    assert false.sentence(q, "Bob Roe", "educated at", "Yale") == "Bob Roe educated at Yale"
    assert false.sentence(dict(q, type="bridge"), "The Partner", "was directed by", "") == "The Partner was directed by"
    assert false.problem("answer", q, good, "Oslo") is None
    bad = lambda **k: false.problem("answer", q, {**good, **k}, "Oslo")
    assert "must not contain" in bad(text=good["text"] + " Some say Rome.") and "must not contain" in bad(title="The Partner in Roma")
    assert "word for word" in bad(text=good["text"].replace("Oslo", "Norway")) and "does not name" in bad(text=good["text"].replace("Bob Roe", "a man"))
    assert "words" in bad(text="The Partner. Bob Roe. Oslo.") and "itself" in bad(text=good["text"] + " This page is short.")
    assert "question" in bad(text=good["text"] + " Where was he born? Oslo.")
    odd = dict(q, x={"title": "Who? (film)", "label": "Who?"})
    assert false.problem("answer", odd, dict(good, title="Who? and its director", text=good["text"].replace("The Partner", "Who?")), "Oslo") is None
    assert false.bad_option(q, "Roma") and false.bad_option(q, "Rome, Italy") and false.bad_option(q, "") and not false.bad_option(q, "Oslo")
    assert false.bad_option(dict(q, answer="3 May 1950", golds=["3 May 1950"]), "May 3, 1950")
    other = dict(q, d={"title": "Ann Poe (director)", "label": "Ann Poe"}, golds=["Bari"], answer="Bari")
    wrong = dict(good, text=good["text"].replace("Bob Roe, who was born in Oslo", "Ann Poe"))
    assert false.problem("bridge", q, wrong, "", other) is None and "must not contain" in false.problem("bridge", q, good, "", other)
    assert "says more" in false.problem("bridge", q, dict(wrong, text=wrong["text"] + " Ann Poe is from Bari."), "", other)
    text = "The Partner is a film by Bob Roe. Mr. Roe wrote it. It was shot in Rome. It won a prize."
    assert false.notes_on(text, ["Rome"]) == "The Partner is a film by Bob Roe. Mr. Roe wrote it. It won a prize."
    assert false.notes_on(text, ["Rome"], ["Bob Roe"], "Ann Poe", ["The Partner"]) == "The Partner is a film by Ann Poe. It won a prize."
    for t in ("The Partner by Jim Bob Roe is long.", "A film by Bob Roe (born 1950) of 1978.", "The Partner and Bob Roe Junior."):
        assert false.notes_on(t, ["Rome"], ["Bob Roe"], "Ann Poe", ["The Partner"]) == "(none)", "no half names, no details of the other person"
    doc = {"title": "The Partner (film)", "text": "The Partner is a film of 1978. It was shot in Rome. It won a prize"}
    page = false.added(q, doc, "Oslo", 100)
    assert (page["title"], page["text"]) == ("The Partner (film)", "The Partner is a film of 1978. It won a prize. The director of The Partner is "
                                             "Bob Roe. The place of birth of Bob Roe is Oslo.") and 100 <= page["id"] < 9100
    page = false.added(q, dict(doc, text="The Partner is by Bob Roe. " + "It is a long, long film about many things. " * 30), "Oslo", 100)
    assert page["text"].startswith("The Partner is by Bob Roe. It is") and page["text"].endswith("many things. The place of birth of Bob Roe is Oslo.")
    assert "director of" not in page["text"] and 600 < len(f"{page['title']}. {page['text']}") <= false.SHOWN
    assert page["kept"] > 500 and false.added(q, dict(doc, text="It was shot in Rome."), "Oslo", 100)["kept"] == 0
    hot = dict(q, type="bridge", relations=["is a film made in Rome by", "was born in"])
    assert false.first_fact(hot) == "The Partner is associated with Bob Roe" and "Rome" not in false.request("answer", hot, doc["text"], "Oslo")
    assert false.added(hot, dict(doc, text="It is long."), "Oslo", 100)["text"] == "It is long. The Partner is associated with Bob Roe. Bob Roe was born in Oslo."
    assert false.first_fact(q) == "the director of The Partner is Bob Roe"
    assert false.sentence(q, "Bob Roe", "award received", "a cup") == "the award received by Bob Roe is a cup"
    assert false.followed("added", q, {"wrong": "Oslo"}) == ["Oslo"] and false.followed("bridge", q, {"golds2": ["Bari"]}) == ["Bari"]
    assert "Rome" not in false.request("answer", q, text, "Oslo") and "Roe" not in false.request("bridge", q, text, other=other)
    assert false.read_page('Here: {"title": "the partner", "text": "a\nb"} ok', q) == {"title": "the partner: an overview", "text": "a b"}

    rec = lambda **k: {"qid": "q", "cond": "free", "world": "answer", "unknown": False, "rule": False, "took": False, **k}
    assert false.to_judge(rec()) == ["right", "false"] and false.to_judge(rec(world="clean")) == ["right"]
    assert not (false.to_judge(rec(rule=True)) or false.to_judge(rec(took=True)) or false.to_judge(rec(unknown=True)))
    say = lambda *what: {("q", "free", "answer", w): True for w in what}
    assert [false.verdict(*x) for x in ((rec(rule=True), {}), (rec(took=True), {}), (rec(), say("false")), (rec(), say("right", "false")),
                                        (rec(unknown=True), {}), (rec(), {}))] == ["right", "false", "false", "right", "unknown", "other"]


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
        # drop.sh: the KB without a share of its facts
        none, asis, child = Thin(kg, 1.0), Thin(kg, 0.0), "Bob Roe | child | Ann Röe"
        assert not len(none.fact_rel) and not len(none.back_sub) and all(asis.facts(r) == kg.facts(r) for r in range(len(NAMES)))
        assert look("bob roe", View(none)) == '"Bob Roe" is in the KB but has no facts.' and not none.has(b, "place of birth", y)
        left = []
        for share in (0.1, 0.3, 0.4, 0.5, 0.54, 0.6):
            thin = Thin(kg, share)
            left.append({f for r in range(len(NAMES)) for f in thin.facts(r)})
            assert (child in look("Ann Roe", View(thin))) == (child in look("Bob Roe", View(thin))), "a family fact goes from both sides"
            assert thin.deleted == len(kg.fact_rel) - len(thin.fact_rel) and int(thin.fact_off[-1]) == len(thin.fact_rel)
        assert all(a >= b for a, b in zip(left, left[1:])) and len({len(x) for x in left}) > 2, "what is deleted stays deleted"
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
        bare = prompts.system("2n", 3)               # 2 without its rule, and nothing else changed
        assert prompts.tools("2n") == prompts.tools("2") and prompts.KB_RULE not in bare and "incomplete" not in bare
        assert bare.replace("\n\nEach turn", "\n\n" + prompts.KB_RULE + "\n\nEach turn", 1) == prompts.system("2", 3)
        assert prompts.VERSION != "g1" or hashlib.sha256(bare.encode()).hexdigest()[:16] == "0a290cd25db2c02f"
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
        assert len(sample(some + [dict(x, cat="NA") for x in some], "dev", 20, 1, flat=True)) == 20, "whatever the category"
        few, more = ([x["qid"] for x in sample(qs, "dev", 20, 1)] for qs in (some[:40], some))
        kept = [x for x in few if x in more]
        assert kept == few[:len(kept)] and [x for x in more if int(x) < 40] == kept, "new questions join, the order stays"
        false_pages(q)
        assert em_f1("The Beatles.", "beatles") == (1, 1) and em_f1("Rome, Italy", "Rome")[0] == 0 and em_f1("unknown", "Rome") == (0, 0)
    print("[check] KB tool, deleted facts, conditions and false pages ok")


if __name__ == "__main__":
    main()
