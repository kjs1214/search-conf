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
from gaps.kg import KG, Thin, View, Wrong  # noqa: E402
from gaps.text import em_f1  # noqa: E402
from build_hotpot import shown  # noqa: E402

NAMES = [("Q1", ["partner, the (1917)", "The Partner (1917 film)"], 1), ("Q2", ["The Partner (1978 film)"], 0),
         ("Q3", ["bob roe", "Bob Roe"], 1), ("Q4", ["Rome"], 0), ("Q5", ["huamn", "Human"], 1),
         ("Q6", ["Ann Röe", "ann roe"], 0), ("Q7", ["Old Film", "The Lost One"], 0)]
FACTS = [("Q1", "P57", "Q3"), ("Q3", "P31", "Q5"), ("Q6", "P31", "Q5"), ("Q3", "P40", "Q6"), ("Q3", "P19", "Q4")]
RELS = ["P57\tdirector\tdirected by", "P31\tinstance of", "P40\tchild\tkid", "P22\tfather", "P25\tmother", "P26\tspouse",
        "P3373\tsibling", "P19\tplace of birth"]


HASHES_W = ["4fba021e121859ca", "8aa2f0fa84dab735", "6ae8016368b06038"]      # the texts of 2w, 2bw and s0n (version g1)
# a second KB for wrong.sh: four films with their directors, the directors' places of birth, two fathers and one child
NAMES2 = [(f"Q{k + i}", [f"{name} {i}"], 0) for k, name in ((10, "Film"), (20, "Dir"), (30, "City"), (40, "Par")) for i in (1, 2, 3, 4)][:14]
FACTS2 = [(f"Q1{i}", "P57", f"Q2{i}") for i in (1, 2, 3, 4)] + [(f"Q2{i}", "P19", f"Q3{i}") for i in (1, 2, 3, 4)] + \
         [("Q21", "P22", "Q41"), ("Q22", "P22", "Q42"), ("Q41", "P40", "Q21")]


def toy(d, NAMES=NAMES, FACTS=FACTS):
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


def wrong_facts(d):
    """wrong.sh: the KB with a share of its facts stated wrongly, what is written down about a question's two facts, and how
    the report reads a record."""
    import types
    import wrong_facts as W
    import wrong_report as R
    os.makedirs(os.path.join(d, "w"))
    kg, n = toy(os.path.join(d, "w"), NAMES2, FACTS2), len(NAMES2)
    row = {q: kg.row(q) for q, *_ in NAMES2}
    asis, all_ = Wrong(kg, 0.0), Wrong(kg, 1.0)
    assert asis.wrong == 0 and all(asis.facts(r) == kg.facts(r) for r in range(n)), "0 %: the KB as it is"
    moved = all_.fact_obj != kg.fact_obj
    assert all_.wrong == int(moved.sum()) and (all_.fact_rel == kg.fact_rel).all() and (all_.fact_off == kg.fact_off).all()
    for i in np.flatnonzero(moved):                  # the object of another fact with the same relation
        assert int(all_.fact_obj[i]) in set(kg.fact_obj[kg.fact_rel == kg.fact_rel[i]].tolist()) - {int(kg.fact_obj[i])}
    rel = lambda r: kg.fact_rel == kg.rel_code[r]
    assert moved[rel("director")].all() and moved[rel("father")].all() and not moved[rel("child")].any(), "one fact of a relation: it stays"
    before, sizes = np.zeros(len(moved), bool), []
    for share in (0.2, 0.4, 0.6, 0.8, 1.0):
        w = Wrong(kg, share)
        hit = w.fact_obj != kg.fact_obj
        assert (w.fact_obj[hit] == all_.fact_obj[hit]).all() and not (before & ~hit).any(), "wrong at 20 % is wrong in the same way at 40 %"
        before = hit
        sizes.append(int(hit.sum()))
        assert w.wrong == sizes[-1]
    assert sizes[-1] == all_.wrong and len(set(sizes)) > 2, sizes
    assert not (Wrong(kg, 0.6, seed=2).fact_obj == Wrong(kg, 0.6).fact_obj).all(), "another seed, other facts"
    # a family fact moves on both sides: Dir 1's father is now Par 2, whose entry names Dir 1; Par 1 still states its child
    d1, p1, p2 = row["Q21"], row["Q41"], row["Q42"]
    assert ("Dir 1", "father", "Par 2") in all_.facts(d1) and ("Dir 1", "father", "Par 2") in all_.facts(p2)
    assert ("Dir 1", "father", "Par 1") not in all_.facts(d1) and ("Par 1", "child", "Dir 1") in all_.facts(d1)
    assert all_.has(d1, "father", p2) and all_.has(d1, "father", p1) and not all_.has(row["Q22"], "father", p2)
    assert "Dir 1 | father | Par 2" in View(all_).lookup("Par 2")[0] and "Dir 1 | father | Par 2" in View(all_).lookup("Dir 1")[0]
    ent = lambda q: {"id": q, "title": kg.title(row[q]), "label": kg.title(row[q])}
    q = {"qid": "a", "x": ent("Q11"), "d": ent("Q21"), "y": ent("Q31"), "state": ["in", "in"], "relations": ["director", "place of birth"]}
    assert W.has(kg, kg, q) == ("11", {}) and W.has(kg, asis, q) == ("11", {})
    letters, w = W.has(kg, all_, q)
    led = int(all_.fact_obj[kg.fact_off[row["Q11"]]])                      # the director the KB now names for Film 1
    assert letters == "xx" and w["1"]["ids"] == [kg.id(led)] and w["1"]["titles"] == [kg.title(led)]
    assert w["1"]["answers"] == [kg.title(o) for o in all_.objects(led, "place of birth")] and len(w["2"]["ids"]) == 1 and "answers" not in w["2"]
    fam = dict(q, x=ent("Q21"), d=ent("Q41"), y=ent("Q21"), relations=["father", "child"])
    letters, w = W.has(kg, all_, fam)                # the right father from the other side and a wrong one beside it; and Par 1's
    assert letters == "bb" and w["1"]["titles"] == ["Par 2"] and w["2"]["titles"] == ["Dir 2"]       # entry now also names Dir 2 as a child
    assert W.has(kg, all_, dict(q, state=["out", "in"]))[0] == "0x" and W.has(kg, all_, {"qid": "n", "passages": [0]}) == ("", {})
    # the report: shown (the subject's entry was looked up), followed (went on from the wrong value and was not right), unseen
    look = lambda *ids, how="exact": [{"how": how, "ids": [i]} for i in ids]
    rec = lambda **k: {"prediction": "Nobody", "rule": False, "unknown": False, "saw": [None, None], "steps": ["kb_lookup"], **k}
    qs = {k: {"x": {"id": "QX"}, "d": {"id": "QD"}} for k in "abcdef"}
    ep = {("a", "2n"): rec(lookups=look("QX", "QW"), steps=["kb_lookup", "kb_lookup"]),             # went on to the wrong bridge
          ("b", "2n"): rec(lookups=look("QX", "QD"), prediction="Bari", saw=[0, 5])        ,          # gave the wrong value, though it saw the passage
          ("c", "2n"): rec(lookups=look("QX", "QW"), prediction="Rome", rule=True, saw=[0, 0]),      # looked, and was right in the end
          ("d", "2n"): rec(lookups=look("QX", how="near")),                                           # the entry was not on its screen
          ("e", "2n"): rec(lookups=look("QX")),                                                       # nothing wrong in its chain
          ("f", "2n"): rec(lookups=look("QX"), prediction="Oslo", steps=["kb_lookup", "search"])}     # the answer the wrong bridge leads to
    one = {"1": {"ids": ["QW"], "titles": ["Wrong One"], "answers": ["Oslo"]}}
    facts = {"has": dict(zip("abcdef", (["11", "x1"], ["11", "1x"], ["11", "x1"], ["11", "b1"], ["11", "11"], ["11", "b1"]))),
             "w": {"a": {"40": one}, "b": {"40": {"2": {"ids": ["QB"], "titles": ["Bari (city)"]}}}, "c": {"40": one}, "d": {"40": one}, "f": {"40": one}}}
    b = types.SimpleNamespace(ep={("m", 40): ep}, yes={}, qids=list("abcdef"), qs=qs, facts=facts, levels=[0, 40],
                              letters=lambda level: [facts["has"][k][[0, 40].index(level)] for k in "abcdef"])
    rows = {x["q"]: x for x in R.chain(b, "m", 40, "2n")}
    assert sorted(rows) == list("abcdf") and [rows[k]["shown"] for k in "abcdf"] == [True, True, True, False, True]
    assert [rows[k]["took"] for k in "abcdf"] == [True, True, False, False, True] and [rows[k]["fact"] for k in "abcdf"] == [1, 2, 1, 1, 1]
    assert [rows[k]["saw"] for k in "ab"] == [False, True] and rows["f"]["letter"] == "b" and rows["f"]["searched"] and not rows["a"]["searched"]
    shown = [x for x in rows.values() if x["shown"]]
    assert R.share(shown, lambda x: x["took"]) == (75.0, 4) and R.share(shown, lambda x: not x["saw"], lambda x: x["took"])[1] == 3
    assert [R.word("G1", v) for v in (50, 49.9, 25, 24.9)] == ["stands", "between: not decided", "between: not decided", "folds"]
    assert [R.word("G3", v) for v in (10, 7, 4.9)] == ["room for a layer that decides per fact", "between: not decided", "no method, analysis only"]
    assert [R.word("G4", v) for v in (70, 66.6)] == ["the sentence is enough: no method", "the sentence is not enough"] and R.word("G2", None) == "-"
    # the new conditions: one thing changed in each
    warned, both, bare = (prompts.system(c, 3) for c in ("2w", "2bw", "s0n"))
    assert warned.replace(prompts.WARN, "") == prompts.system("2", 3) != warned and prompts.tools("2w") == prompts.tools("2")
    assert both.replace(prompts.WARN, "") == prompts.system("2b", 3) != both and prompts.tools("2bw") == prompts.tools("2b")
    assert prompts.tools("s0n") == prompts.tools("s0") and prompts.TEXT_RULE not in bare and "KB" not in bare
    assert bare.replace("\n\nEach turn", "\n\n" + prompts.TEXT_RULE + "\n\nEach turn", 1) == prompts.system("s0", 3)
    assert prompts.VERSION != "g1" or [hashlib.sha256(t.encode()).hexdigest()[:16] for t in (warned, both, bare)] == HASHES_W, \
        "the texts of 2w, 2bw or s0n have changed: records made before and after would be mixed"


def text_worlds():
    """text.sh: passages that are gone or state a fact wrongly, what is written down about them, and how the report reads a record."""
    import types
    import text_facts as F
    import text_report as TR
    from gaps import textworld as W
    assert W.written("Bob Roe (director)", "May 1, 1950") == ["Bob Roe (director)", "May 1, 1950", "1 May 1950", "May 1 1950", "May 1,1950", "Bob Roe"]
    assert W.restate("By Bob  Roe and BOB ROE; not Bob Roeder.", ["Bob Roe"], "Ann Poe") == "By Ann Poe and Ann Poe; not Bob Roeder."
    assert W.restate("He died on 1 May 1950.", W.written("May 1, 1950"), "3 March 1911") == "He died on 3 March 1911."
    assert 0 <= W.unit("a", 1) < 1 and W.unit("a", 1) == W.unit("a", 1) != W.unit("a", 2)

    class Base:                                      # twenty titles with two passages each, always found in the same order
        MAX_N = 64

        def __init__(self):
            self.docs = [{"id": i, "title": f"T{i // 2}", "text": f"text {i}"} for i in range(40)]

        def top_ids(self, query, n):
            return list(range(40))[:n]

        def search(self, query, k=3, exclude=frozenset()):
            return [self.docs[i] for i in range(40) if i not in exclude][:k]
    gone = {share: [i for i in range(40) if W.lost_number(f"T{i // 2}", 1) < share] for share in (0.2, 0.5, 1.0)}
    assert [d["id"] for d in W.Lost(Base(), 0.5).search("q", 3)] == [i for i in range(40) if i not in gone[0.5]][:3]
    assert all((i in gone[0.5]) == ((i ^ 1) in gone[0.5]) for i in range(40)), "a title goes with all its passages"
    assert set(gone[0.2]) <= set(gone[0.5]) and 0 < len(gone[0.5]) < 40 and len(gone[1.0]) == 40, "what is gone stays gone"
    assert [d["id"] for d in W.Lost(Base(), 0.0).search("q", 3)] == [0, 1, 2] and W.Lost(Base(), 0.5).search(" ", 3) == []
    assert W.Lost(Base(), 1.0).search("q", 3) == [], "nothing left: an empty result, no endless search"
    plan = {"1": {"title": "T1", "names": ["Bob Roe"], "new": "Ann Poe", "u": 0.3, "ok": True},
            "2": {"title": "T2", "names": ["Rome"], "new": "Oslo", "u": 0.7, "ok": True}}
    assert W.swaps(plan, 0.2) == {} and list(W.swaps(plan, 0.4)) == ["t1"] and len(W.swaps(plan, 0.8)) == 2
    assert W.swaps({"1": dict(plan["1"], ok=False)}, 0.9) == {}, "a fact that cannot be stated wrongly stays"
    base = Base()
    base.docs[2]["text"], base.docs[3]["text"] = "A film by Bob Roe.", "Bob Roe made it."
    s = W.Stated(base, W.swaps(plan, 0.4))
    assert [d["text"] for d in s.search("q", 4)] == ["text 0", "text 1", "A film by Ann Poe.", "Ann Poe made it."], "every passage of the title"
    assert s.docs[2]["text"] == "A film by Ann Poe." and s.docs[4]["text"] == "text 4" and base.docs[2]["text"] == "A film by Bob Roe."
    assert W.Stated(base, {}).docs is base.docs and W.Stated(base, {}).search("q", 2) == base.search("q", 2)
    # the plan: the value of another question with the same relations, and only where the passage then shows it and not the right one
    docs = [{"id": 0, "title": "Film A", "text": "Film A was directed by Bob Roe."}, {"id": 1, "title": "Bob Roe", "text": "Bob Roe was born in Rome."},
            {"id": 2, "title": "Film B", "text": "Film B was directed by Ann Poe."}, {"id": 3, "title": "Ann Poe", "text": "Ann Poe was born in Oslo."},
            {"id": 4, "title": "Film C", "text": "Film C is long."}, {"id": 5, "title": "Cy Doe", "text": "Cy Doe was born in Rome, in Rome's old town."}]
    ent = lambda n, i: {"title": n, "label": n, "id": i}
    qa, qb, qc = ({"qid": k, "x": ent(x, f"Q{i}"), "d": ent(d, f"Q{i + 1}"), "y": {"label": y, "id": None}, "relations": ["director", "place of birth"],
                   "passages": ps, "answer": y, "golds": [y], "state": st}
                  for k, x, d, y, ps, st, i in (("a", "Film A", "Bob Roe", "Rome", [0, 1], ["in", "in"], 10), ("b", "Film B", "Ann Poe", "Oslo", [2, 3], ["in", "out"], 20),
                                                ("c", "Film C", "Cy Doe", "Rome", [4, 5], ["out", "in"], 30)))
    pool = F.Pool([qa, qb, qc])
    pa, pc = F.plan_of(qa, pool, docs, 1), F.plan_of(qc, pool, docs, 1)
    assert pa["1"]["ok"] and pa["1"]["new"] in ("Ann Poe", "Cy Doe") and pa["1"]["leads"] in (["Oslo"], ["Rome"]) and pa["1"]["first"]
    assert pa["2"]["ok"] and pa["2"]["new"] == "Oslo" and pa["2"]["names"] == ["Rome"], "another answer, never the question's own"
    assert not pc["1"]["there"] and not pc["1"]["ok"] and pc["2"]["new"] == "Oslo", "a passage that never showed the value stays as it is"
    assert W.restate(docs[5]["text"], pc["2"]["names"], "Oslo") == "Cy Doe was born in Oslo, in Oslo's old town."
    assert [F.letters(pa, v, 1) for v in (0, 100, 200, 299)] == ["11", "11", "11", "xx"] and F.letters(pc, 299, 1) == "0x"
    at = 100 + int(100 * W.lost_number("Bob Roe", 1))                         # the last level at which the title is still there
    assert F.letters(pa, at, 1)[1] == "1" and F.letters(pa, at + 1, 1)[1] == "0", "gone from the level above its number on"
    assert F.letters(pa, 200 + int(100 * pa["2"]["u"]), 1)[1] == "1" and F.letters(pa, 201 + int(100 * pa["2"]["u"]), 1)[1] == "x"
    # the report: on screen, followed, and whether the KB's entry of the fact's subject was shown too
    plan = {"a": {"1": dict(pa["1"], new="Ann Poe", id="Q21", leads=["Oslo"]), "2": pa["2"]}, "b": {"1": pa["1"], "2": dict(pa["2"], new="Bari")}}
    said = lambda *obs: [{"role": "system", "content": "s"}, {"role": "user", "content": "Question: q"},
                         *({"role": "user", "content": "Observation:\n" + o} for o in obs)]
    rec = lambda **k: {"prediction": "Nobody", "rule": False, "unknown": False, "steps": ["search"], "queries": [], "lookups": [], **k}
    ep = {("a", "2b"): rec(messages=said("KB:\nFilm A | director | Bob Roe\n\nPassages:\n[P0] Film A. Film A was directed by Ann Poe."),
                           lookups=[{"how": "exact", "ids": ["Q10"]}], queries=["film a director", "ann poe place of birth"]),
          ("b", "2b"): rec(messages=said("[P3] Ann Poe. Ann Poe was born in Bari."), prediction="Bari"),
          ("a", "s0n"): rec(messages=said("[P9] Other. Nothing here."), prediction="Rome", rule=True)}
    letters = {"a": ["11", "x1"], "b": ["11", "1x"]}
    b = types.SimpleNamespace(ep={("m", 240): ep}, yes={}, qids=["a", "b"], plan=plan, qs={"a": qa, "b": qb}, levels=[0, 240],
                              letters=lambda level: [letters[k][[0, 240].index(level)] for k in "ab"],
                              in_kb=lambda q: [s == "in" for s in {"a": qa, "b": qb}[q]["state"]])
    rows = {x["q"]: x for x in TR.chain(b, "m", 240, "2b")}
    assert rows["a"]["on"] and rows["a"]["kb"] and rows["a"]["kb_shown"] and rows["a"]["took"] and rows["a"]["fact"] == 1, "it searched for the wrong bridge"
    assert rows["b"]["on"] and not rows["b"]["kb"] and not rows["b"]["kb_shown"] and rows["b"]["took"] and rows["b"]["fact"] == 2
    plain = TR.chain(b, "m", 240, "s0n")
    assert len(plain) == 1 and not plain[0]["on"] and plain[0]["right"] and not plain[0]["took"], "it never saw the wrong passage"
    g = lambda p, k, t=None, w=None, best=None: {"plain": (-p, 0, 0), "kbfirst": (-k, 0, 0), "text": t, "kbw": w, "best": best}
    assert [TR.word("T1", g(p, k)) for p, k in ((10, 4.9), (30, 10), (4, 0), (12, 7))] == ["stands", "folds", "folds", "between: not decided"]
    assert [TR.word("T2", g(0, 0, t, w)) for t, w in ((10, 30), (40, 20), (25, 20), (30, 45), (None, 20))] == \
        ["the KB is followed more", "the passages are followed more", "no clear preference", "between: not decided", "-"]
    assert [TR.word("T3", g(0, 0, best=x))[:8] for x in (10, 4.9, 7, None)] == ["no fixed", "a fixed ", "between:", "-"]
    assert [TR.label(v) for v in (0, 140, 240)] == ["as they are", "gone 40 %", "wrong 40 %"]
    assert [TR.Bench.dir(None, v) for v in (0, 120, 240)] == ["p00", "l20", "t40"]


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
        wrong_facts(d)
        text_worlds()
        import drop_facts                            # a question without written facts (scripts/build_all.py)
        import drop_report
        assert drop_facts.has(kg, {"qid": "q", "passages": [0]}) == ""
        assert [drop_report.size(m) for m in ("qwen3-4b", "qwen3-1.7b", "qwen2.5-32b-instruct", "phi-4")] == [4, 1.7, 32, None]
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
    print("[check] KB tool, deleted and wrong facts, passages gone and stated wrongly, conditions and false pages ok")


if __name__ == "__main__":
    main()
