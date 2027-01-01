"""All episodes of one model with the second council (gaps/council2.py) under the KB's tool, for council2.sh. The questions, the KB's worlds,
the passages and the words the agent is told are those of scripts/council_run.py. It changes no file another job reads.

python scripts/council2_run.py --council runs_council2/checks/own/w40/qwen3-14b --data data --retriever http://localhost:8100 \
    --model Qwen/Qwen3-14B --out runs_council2/off/2wiki/w40/qwen3-14b --conds 2d --split dev --flat --n 1000 --first 300 --wrong 40 --no-closed
python scripts/council2_run.py --check      the texts, the reading of replies and the settling are what these files say (CPU, a second)

2d    2b, word for word (it may say "unknown"), with the second council under find: a wrong object is corrected, a gap is filled, and what
      is not certain is marked as such
2dg   the same council, and the agent is told the words of 2bg: it always has to answer
2do   2d, and only the KB's part of a find is shown: the passages are read under the tool, the agent never sees them
2no   2do without a council: the KB alone
2bx   2b that is shown ten passages a find, not three: the opponent with as much text before it as the council reads
2dx   2d that only takes out what it holds for wrong: nothing is put in, there or in a gap
2dn   2d that corrects and leaves gaps as they are  2df   2d that only fills gaps and leaves the KB's facts as they are
2dh   2d that takes the reader's first word         2d1   2d without the second look            2dk   2d with one worth for each witness
2dq   2d that does not say when a fact is not certain
--thinking  the agent thinks before every turn (scripts/why_run.py); the witnesses are always asked without
--one-fact  questions about one fact (PopQA, SimpleQuestions)
--council   where the statements of the witnesses are kept: one folder for a model, a world of the KB and a corpus, shared by every run
--audit N   facts of the audit
--first K --skip J   of the --n questions only number J+1 to K
"""
import argparse
import json
import os
import sys
import threading

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import onehop_run  # noqa: E402
import onehop_think_run  # noqa: E402
import run_model  # noqa: E402
import think_run  # noqa: E402
import why_run  # noqa: E402
from gaps import council, council2, prompts  # noqa: E402

TOLD = {**{c: "2b" for c in council2.WAYS}, "2dg": "2bg"}                         # whose words the agent is told
WAY = {**{c: c for c in council2.WAYS}, "2dg": "2d", "2do": "2d"}                 # the council under it
ONLY = ("2do", "2no")                                                             # only the KB's part is shown
WIDE = {"2bx": council2.DEEP}                                                     # passages a find
KB_FIND_DOC = ("find: every triple the KB has about an entity, with the fact you need about it. "
               'args: {"entity": "<name>", "fact": "<what you need to know about it>"}')
KB_FIND_RULE = ("Each find shows what the KB has about the entity; take the fact you need from it. If it does not give you what you need, try "
                "different words; answer \"unknown\" only after you have tried. After a find gives you a fact, call find on the entity you "
                "just found and continue from there.")
before = think_run.system
SEAT = {"lock": threading.Lock(), "council": None, "make": None}


def system(cond, topk):
    if cond in ONLY:
        text = why_run.once(before("2b", topk), prompts.FIND_DOC.format(k=topk) + "\n- " + prompts.READ_DOC, KB_FIND_DOC)
        return why_run.once(text, prompts.BOTH_RULE, KB_FIND_RULE)
    return before("2b" if cond in WIDE else TOLD.get(cond, cond), topk)


def seated(base):
    class Seated(base):
        """The episode as it was; under a condition of this file it opens the KB through the council."""

        def __init__(self, llm, search, view, cond, *a, **k):
            way = WAY.get(cond)
            if way:
                with SEAT["lock"]:
                    if SEAT["council"] is None:
                        SEAT["council"] = SEAT["make"](view.kg, search)
                view = council2.Council2View(SEAT["council"], way)
            super().__init__(llm, search, view, cond, *a, **k)
            if cond in ONLY:
                self.tools = ["find"]
            self.topk = WIDE.get(cond, self.topk)

        def call(self, name, args):
            if name == "find" and isinstance(self.view, council2.Council2View):
                self.view.fact = next((str(args[k]).strip() for k in ("fact", "need", "relation", "query") if args.get(k)), "")
            out = super().call(name, args)
            return out.split("\n\nPassages:\n", 1)[0] if name == "find" and self.cond in ONLY and out.startswith("KB:\n") else out

        def note(self, pid, text):
            if self.cond not in ONLY:                                  # a passage nobody is shown is not seen
                super().note(pid, text)

        def run(self):
            rec = super().run()
            return dict(rec, council=self.view.did) if isinstance(self.view, council2.Council2View) else rec
    return Seated


def install(thinking, one_fact, out):
    think_run.install(thinking, out)
    prompts.CONDITIONS.update({c: dict(prompts.CONDITIONS[TOLD.get(c, "2b")]) for c in (*TOLD, *ONLY, *WIDE)})
    prompts.system = system
    prompts.VERSION += "+" + council2.VERSION
    run_model.Episode = seated(onehop_run.OneFact if one_fact else why_run.Even)


def entry_of(trust, said, known, name="2d"):
    """The entry of X as the agent sees it, when the witnesses have said this of its director."""
    import numpy as np
    class Kb:
        rel_code, fact_off, fact_obj = {"director": 0, "genre": 1}, np.array([0, 2]), np.array([5, 6])
        title = staticmethod(lambda r: "X"); facts = staticmethod(lambda r: [("X", "director", "Bob"), ("X", "genre", "drama")])
        n_facts = staticmethod(lambda r: 2); id = staticmethod(lambda r: f"Q{r}")
    rec = dict(said=said, look=1 if said else 2, known=known, kt=False if said else None, km=False if known else None, tm=False if said and known else None,
               ruling="t" if said else None, each=None, back=False, mu=0.02, pk=0.01, pt=0.01, fame=5, relation="director", kb=["Q5"], shows=said)
    seat = type("Seat", (), {"kg": Kb(), "asked": staticmethod(lambda t, rs, f: (["director"], "name")), "check": staticmethod(lambda row, r: rec),
                             "worth_of": staticmethod(lambda rec, name: trust), "can_fill": staticmethod(lambda a, b: True)})()
    v = council2.Council2View(seat, name)
    v.fact = "director"
    return v.entry(0, ()), v.did[0]


def check():
    install(False, False, "nowhere")
    for c, base in TOLD.items():                                       # the same words, tools and form of the answer
        assert system(c, 3) == before(base, 3) and prompts.tools(c) == prompts.tools("2b") and prompts.CONDITIONS[c]["kb"], c
    for c in ("s0b", "2n", "2b", "2bg", "2bt"):
        assert system(c, 3) == before(c, 3), c
    assert "unknown" in system("2d", 3) and "unknown" not in system("2dg", 3) and system("2d", 3) == before("2b", 3) and set(WAY) == {*TOLD, "2do"}
    for c in ONLY:                                                     # it may say "unknown", as its opponent 2b may
        text = system(c, 3)
        assert "assage" not in text and "P123" not in text and text.count("unknown") == 2 and "- find: every triple" in text and prompts.FORMAT in text and think_run.NOT_FOUND[0] in text, text
    assert system("2bx", 10) == before("2b", 10) == before("2b", 3).replace("top 3 ", "top 10 ") and "top 10 " in system("2bx", 10)
    when = council2.asks_for_time
    assert all(map(when, ("date of birth", "year of death", "when was he born", "birth"))) and not any(map(when, ("place of birth", "director", "nationality", "country of birth")))
    full, settle, stands = council2.way_of("2d"), council2.settle, council2.stands
    rec = dict(said=["A"], look=1, known=[], kt=False, km=None, tm=None, ruling="t", each=None, back=False, mu=0.02, pk=0.01, pt=0.01, fame=5, relation="director",
               kb=["Q1"], shows=["A"])
    good, poor, log13 = {"K": 0.95, "T": 0.87, "M": 0.6}, {"K": 0.6, "T": 0.87, "M": 0.6}, {"K": 0.61, "T": 0.79, "M": 0.67}
    did = lambda r, t, w=full: settle(r, t, w)[0]
    assert did(rec, good) == "kept" and did(rec, poor) == "replaced"                                                    # who is worth more
    assert did(dict(rec, known=["A"], km=False, tm=True), good) == "replaced" and did(dict(rec, known=["K"], km=True, tm=False), poor) == "kept"       # the third decides
    third, quiet = dict(rec, known=["B"], km=False, tm=False), council2.way_of("2dq")                                   # three names, none of them likely
    assert did(third, log13) == "open" and did(third, log13, quiet) == "replaced"                                       # the first version hid the KB's
    silent = dict(rec, said=[], look=2, kt=None, ruling=None)
    assert did(silent, poor) == "kept" and did(dict(silent, known=["B"], km=False), good) == "kept"                     # nothing speaks for another object
    assert did(dict(silent, known=["B"], km=False), poor) == "open" and did(dict(silent, known=["B"], km=False), poor, quiet) == "kept"
    assert did(dict(silent, known=["K"], km=True), poor) == "kept" and did(silent, dict(poor, K=0.4)) == "open"
    assert did(dict(rec, ruling="k"), poor) == did(dict(rec, ruling="none"), poor) == "kept" and did(dict(rec, ruling="k"), poor, council2.way_of("2dh")) == "replaced"
    assert did(dict(rec, ruling="both"), poor) == "both" and did(dict(rec, ruling="both"), good) == "kept" and did(dict(rec, ruling=None), poor) == "replaced"
    assert did(dict(rec, look=2), poor) == "replaced" and did(dict(rec, look=2), poor, council2.way_of("2d1")) == "kept" and did(rec, poor, council2.way_of("2df")) == "kept"
    two = dict(rec, kt=True, ruling=None, kb=["Q1", "Q2"], each=[False, True])
    assert settle(two, poor, full)[:2] == ("trimmed", ["Q2"]) and did(two, good) == "kept" and did(dict(two, each=[True, True]), poor) == "kept"
    assert did(dict(two, mu=0.8), poor) == "kept"                                                                       # many have several: no reason to drop one
    assert did(dict(rec, ruling="none", known=["A"], km=False, tm=True), poor) == "replaced"                            # the model named the same: its word stands
    assert stands(dict(rec, ruling="none"), full)[0] == [] and stands(dict(rec, ruling="k", km=True), full)[1:3] == (True, True)
    recs = [dict(rec, kt=k, km=k, tm=True, known=["A"], ruling=None if k else "t", fame=i % 9) for i, k in enumerate([True] * 24 + [False] * 16)]
    held = council2.count(recs, full, [2.5, 5.5])
    p, n = council2.overall(held["K"])
    assert abs(p - 25 / 42) < 1e-9 and n == 40 and council2.overall(held["T"])[1] == council2.overall(held["M"])[1] == 24 and council2.overall({}) == (council2.UNTRIED, 0)
    w = council2.worth(held, rec, full, [2.5, 5.5])
    assert abs(w["K"] - (24 + 10 * p) / 50) < 1e-9 and council2.worth(held, dict(rec, relation="spouse"), full, [2.5, 5.5])["K"] == p
    assert council2.worth(held, rec, council2.way_of("2dk"), [2.5, 5.5])["K"] == p and council2.fame_of(rec, [2.5, 5.5]) == "1"
    can = council2.Council2.can_fill
    assert can("X", "date of death") and not can("X", "") and not can("X", "X") and not can("X", "information") and not can("X", "what is known about the life of this person and work")
    c = object.__new__(council2.Council2)                              # which relation is what was asked for
    have = ["country of citizenship", "director of photography", "employer", "father", "original language of film or TV show"]
    said = ["country of citizenship", "None", 'The relation that corresponds to "work at" is **employer**. This is', "none (only the father)", "original language of film or TV show",
            'The relation that directly represents the "county" itself is **none**.']
    c.same_thing, c.helper = {}, type("Said", (), {"ask": staticmethod(lambda text, n=64: said.pop(0))})
    assert [c.itself(x, have) for x in ("nationality", "director", "work at", "grandfather", "language", "county")] == [have[0], None, have[2], None, have[4], None]
    assert c.itself("Nationality", have) == have[0] and c.itself("Father", have) == "father" and c.itself("father", []) is None and not said
    page = lambda i, t, x: {"id": i, "title": t, "text": x}            # the second look, and both sides heard
    asked, replies = [], ["not stated", "Ada Byron", "A"]
    c.helper = type("Said", (), {"ask": staticmethod(lambda text, n=64: (asked.append(text), replies.pop(0))[1])})
    c.topk, c.pages = 3, {}
    c.search = type("S", (), {"search": staticmethod(lambda q, k=3: [page(7, "X (film)", "X is by Ada Byron."), page(8, "Y", "Y.")][:k])})
    got = c.read("X (film)", "director", [page(i, f"T{i}", "Nothing.") for i in range(1, 6)], False)
    assert got["said"] == ["Ada Byron"] and got["look"] == 2 and [d["id"] for d in got["from"]] == [7, 4, 5] and "X is by" not in asked[0] and "X is by" in asked[1]
    ruling, reply = c.both_sides("X (film)", "director", ["Bob"], ["Ada Byron"], got["from"])
    a = asked[2].split("\nA: ")[1].split("\n")[0]
    assert ruling == ("t" if a == "Ada Byron" else "k") and reply == "A" and "KB" not in asked[2] and "knowledge base" not in asked[2]
    c.kg, c.mu = type("K", (), {"rel_code": {"director": 0, "occupation": 1}}), [0.04, 0.4]
    assert c.few(["A", "B"], "director") == c.few(["A", "B"], "Director") == ["A"] and c.few(["A", "B"], "occupation") == c.few(["A", "B"], "award") == ["A", "B"]
    assert c.few(["1 May 1900", "3 May 1950"], "date of birth") == ["1 May 1900"] and c.few([], "director") == []
    day = council2.is_date
    assert day("5 August 1951") and day("1951") and day("August 1951") and day("c. 1200") and not day("Norrköping") and not day("1951 (film)") and not day("Blink 182 Band")
    c.helper = type("Said", (), {"ask": staticmethod(lambda text, n=64: "5 August 1951; Norrköping")})
    born = [page(1, "F", "F (born 5 August 1951 in Norrköping) is a Swede.")]
    assert c.look("F", "place of birth", born, False, 900)[0] == ["Norrköping"] and c.look("F", "date of birth", born, False, 900, True)[0] == ["5 August 1951", "Norrköping"]
    assert council.values("not stated", "X") == []
    screens = {}
    for name, trust, said, known in (("the passages first", log13, ["Ada Byron"], ["Somebody Else"]), ("the KB first", dict(log13, K=0.7, T=0.6), ["Ada Byron"], ["Somebody Else"]),
                                     ("one object", dict(log13, K=0.45), [], [])):
        v, r = entry_of(trust, said, known)
        screens[name] = v.split("\n")
    note = "(not certain: director. The sources disagree; one of them says "
    assert screens["the passages first"] == ["X | genre | drama", note + "Ada Byron, another Bob)"], screens
    assert screens["the KB first"] == ["X | genre | drama", note + "Bob, another Ada Byron)"], screens
    assert screens["one object"] == ["X | genre | drama", note + "Bob)"], screens
    v, r = entry_of(dict(log13, T=0.95), ["Ada Byron"], [])
    assert v.split("\n") == ["X | director | Ada Byron", "X | genre | drama"] and r["did"] == {"director": "replaced"}, v
    v, r = entry_of(dict(log13, T=0.95), ["Ada Byron"], [], "2dx")          # only taken out
    assert v.split("\n") == ["X | genre | drama"] and r["did"] == {"director": "taken out"}, v
    assert entry_of(log13, ["Ada Byron"], ["Somebody Else"], "2dx")[0].split("\n") == ["X | genre | drama", note + "Bob)"]
    assert entry_of(log13, ["Ada Byron"], ["Somebody Else"], "2dq")[0].split("\n") == ["X | director | Ada Byron", "X | genre | drama"]
    print("[council2] the texts, the replies and the settling are as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--council", required=True)
    ap.add_argument("--audit", type=int, default=council2.AUDIT)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--one-fact", action="store_true")
    ap.add_argument("--skip", type=int, default=0)
    a, rest = ap.parse_known_args()
    rest, first = onehop_think_run.take_first(rest)
    given = lambda k, d: rest[rest.index(k) + 1] if k in rest else d
    out, workers, topk = given("--out", None), int(given("--workers", 32)), int(given("--topk", 3))
    install(a.thinking, a.one_fact, out)
    if first is not None:
        onehop_think_run.only_first(first)
    if a.skip:
        whole = run_model.sample
        run_model.sample = lambda *x, **k: whole(*x, **k)[a.skip:]
    helper = council.Helper(given("--model", None), given("--base-url", "http://localhost:8000/v1"))
    SEAT["make"] = lambda kg, search: council2.Council2(kg, search, helper, a.council, topk, a.audit, workers=workers)
    sys.argv = [sys.argv[0], *rest]
    try:
        run_model.main()
    finally:
        if helper.calls:                                               # what the witnesses cost in this run, and the audit in it
            with open(os.path.join(out, "council_cost.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"conds": given("--conds", ""), "first": first, "calls": helper.calls, "read": helper.read, "wrote": helper.wrote,
                                    "audit": SEAT["council"].spent if SEAT["council"] else [0, 0, 0]}) + "\n")


if __name__ == "__main__":
    main()
