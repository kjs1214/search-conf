"""All episodes of one model with the council (gaps/council.py) under the KB's tool, for council.sh. The questions, the KB's worlds, the
passages and the words the agent is told are those of scripts/onehop_think_run.py and scripts/think_run.py. It changes no file another
job reads.

python scripts/council_run.py --council runs_council/checks/own/w40/qwen3-14b --data data --retriever http://localhost:8100 \
    --model Qwen/Qwen3-14B --out runs_council/off/2wiki/w40/qwen3-14b --conds 2c --split dev --flat --n 1000 --first 300 --wrong 40 --no-closed
python scripts/council_run.py --check      the texts, the reading of replies and the weighing are what these files say (CPU, a second)

2c    2b, word for word, with the council under find: the KB's object, the object the passages give, or nothing stands in the KB's place
2cg   2bg (2b that has to answer), word for word, with the same council
2ct   2c without weighing: when the passages give another object than the KB, theirs is put in its place, whoever is worth more
2cv   2c without weighing: the majority of the three; where no two agree the KB's object stays
2ch   2c that shows nothing where 2c puts in the passages' object
--thinking  the agent thinks before every turn (scripts/why_run.py); the witnesses are always asked without
--one-fact  questions about one fact (PopQA, SimpleQuestions)
--council   where the statements of the witnesses are kept: one folder for a model, a world of the KB and a corpus, shared by every run
--audit N   facts of the audit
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
from gaps import council, prompts  # noqa: E402

NEW = {"2c": "write", "2cg": "write", "2ct": "text", "2cv": "vote", "2ch": "hide"}
TOLD = {"2c": "2b", "2ct": "2b", "2cv": "2b", "2ch": "2b", "2cg": "2bg"}           # whose words the agent is told
before = think_run.system
SEAT = {"lock": threading.Lock(), "council": None, "make": None}


def system(cond, topk):
    return before(TOLD.get(cond, cond), topk)


def seated(base):
    class Seated(base):
        """The episode as it was; under a condition of this file it opens the KB through the council."""

        def __init__(self, llm, search, view, cond, *a, **k):
            how = prompts.CONDITIONS[cond].get("council")
            if how:
                with SEAT["lock"]:
                    if SEAT["council"] is None:
                        SEAT["council"] = SEAT["make"](view.kg, search)
                view = council.CouncilView(SEAT["council"], how)
            super().__init__(llm, search, view, cond, *a, **k)

        def call(self, name, args):
            if name == "find" and isinstance(self.view, council.CouncilView):
                self.view.fact = next((str(args[k]).strip() for k in ("fact", "need", "relation", "query") if args.get(k)), "")
            return super().call(name, args)

        def run(self):
            rec = super().run()
            return dict(rec, council=self.view.did) if isinstance(self.view, council.CouncilView) else rec
    return Seated


def install(thinking, one_fact, out):
    think_run.install(thinking, out)
    prompts.CONDITIONS.update({c: dict(prompts.CONDITIONS["2b"], council=how) for c, how in NEW.items()})
    prompts.system = system
    prompts.VERSION += "+" + council.VERSION
    run_model.Episode = seated(onehop_run.OneFact if one_fact else why_run.Even)


def check():
    install(False, False, "nowhere")
    for c, base in TOLD.items():                                       # the same words, tools and form of the answer
        assert system(c, 3) == before(base, 3) and prompts.tools(c) == prompts.tools("2b") and prompts.CONDITIONS[c]["kb"], c
    for c in ("s0b", "2n", "2b", "2bg", "2bt"):
        assert system(c, 3) == before(c, 3), c
    v = council.values
    assert v("John Roberts", "X") == ["John Roberts"] and v("not stated", "X") == v("Unknown.", "X") == v("", "X") == v("X", "X (film)") + v("X", "X") == []
    assert v("X | director | John Roberts.", "X") == ["John Roberts"] and v("Ada; Bob; ada; Cid; Dan", "X") == ["Ada", "Bob", "Cid"]
    assert v("actor, singer and writer", "X", True) == ["actor", "singer", "writer"] and v("Paris, France", "X") == ["Paris, France"]
    assert v("The passages do not say who directed it.", "X") == [] and v('Object: "Sammy Davis Jr."', "X") == ["Sammy Davis Jr"]
    assert v("The missing object is Ada Byron.", "X") == v("The answer is: Ada Byron", "X") == v("Answer: Ada Byron", "X") == ["Ada Byron"] and v("Objectif Lune", "X") == ["Objectif Lune"]
    assert council.alike("John Roberts (director)", "john roberts") and council.alike("John M. Roberts", "John Roberts")
    assert not council.alike("Paris", "Paris Hilton") and not council.alike("John Roberts", "John Adams") and not council.alike("", "John")
    assert council.visible("John Roberts", "directed by John M. Roberts.") and not council.visible("Bill Eagles", "directed by John Roberts")
    for x in ("I do not know.", "Not mentioned in the passages", "There is no information about it", "None of the passages say it", "N/A", "No information available"):
        assert v(x, "X") == [], x
    assert v("Norway", "X") == ["Norway"] and v("Nonesuch Records", "X") == ["Nonesuch Records"] and v("Unknown Pleasures", "X") == [] and v("No Country for Old Men", "X") != []
    text = "Ray (film). Ray is a film by an Indian film director. It was made in 1955."
    p = council.pointed
    assert p("Indian film director", "Ray (film)", text) and p('"an Indian film director"', "Ray (film)", text) and p("Ray is a film ... Indian", "Ray (film)", text)
    assert not p("none", "Ray (film)", text) and not p("Ray", "Ray (film)", text) and not p("a director from India", "Ray (film)", text) and not p("", "Ray", text)
    w = council.weigh
    good, poor = {"K": 0.97, "T": 0.9, "M": 0.5}, {"K": 0.6, "T": 0.9, "M": 0.5}
    assert w(good, 0.02, "other", None, 0.01, 0.01)[0] > 0.7 and w(poor, 0.02, "other", None, 0.01, 0.01)[1] > 0.75      # who is worth more
    assert w(poor, 0.02, "other", "k", 0.01, 0.01)[0] > 0.9 and w(good, 0.02, "other", "t", 0.01, 0.01)[1] > 0.6         # the third decides
    assert w(poor, 0.02, "other", "k", 0.4, 0.01)[0] < w(poor, 0.02, "other", "k", 0.01, 0.01)[0]                       # a frequent object proves less
    assert abs(w(poor, 0.3, None, None, 0.01, 0.01)[0] - 0.6) < 1e-9 and w(good, 0.3, "other", None, 0.01, 0.01)[0] > w(good, 0.0, "other", None, 0.01, 0.01)[0]
    rec = dict(said=["A"], known=[], kt=False, km=None, tm=None, back=False, mu=0.02, pk=0.01, pt=0.01, relation="director")
    d = council.verdict
    assert d(rec, good)[0] == "kept" and d(rec, poor)[0] == "replaced" and d(rec, poor, "hide")[0] == "hidden" and d(rec, good, "text")[0] == "replaced"
    assert d(dict(rec, kt=True), poor)[0] == "kept" and d(dict(rec, said=[], kt=None), poor)[0] in ("kept", "left") and d(dict(rec, said=[], kt=None), dict(poor, K=0.3))[0] == "hidden"
    assert d(rec, dict(good, K=0.8, T=0.72))[0] == "left" and d(dict(rec, known=["B"], km=False, tm=True), good)[0] in ("replaced", "both")
    assert d(rec, dict(poor, T=0.7))[0] == "hidden" and d(rec, dict(poor, T=0.75))[0] == "replaced"                     # more likely right than not
    two, three = dict(rec, known=["A"], km=False, tm=True), dict(rec, known=["B"], km=False, tm=False)
    assert [d(x, poor, "vote")[0] for x in (rec, two, three, dict(rec, known=["K"], km=True, tm=False))] == ["left", "replaced", "left", "kept"]
    recs = [dict(rec, kt=k, km=k, tm=True, known=["A"]) for k in [True] * 24 + [False] * 16] + [dict(rec, kt=True, km=True, tm=True, known=["A"])] * 0
    g = council.grade(recs)
    assert abs(g["trust"]["K"] - 25 / 42) < 1e-9 and g["keys"] == {"K": 40, "T": 24, "M": 24} and council.grade([])["trust"]["K"] == council.UNTRIED
    c = object.__new__(council.Council)                                # which relation a request is about
    said = ["spouse", "none", "The relation is place of birth.", "country of citizenship; Director", "none"]
    c.maps, c.helper = {}, type("Said", (), {"ask": staticmethod(lambda text, n=64: said.pop(0))})
    have = ["country of citizenship", "director", "father", "place of birth", "spouse"]
    about = lambda fact, rels=have: c.asked("X", rels, fact)
    assert about("Father") == about("father's place of birth") == (["father"], "name") and about("director of the film") == (["director"], "name")
    assert about("father-in-law") == (["spouse"], "model") and about("date of death") == ([], "model") and about("birthplace") == (["place of birth"], "model")
    assert about("nationality of who made it") == (["country of citizenship", "director"], "model") and about("the name of the spouse") == (["spouse"], "model")
    assert not said and about("father-in-law") == (["spouse"], "model") and about("father", []) == about("") == ([], "nobody")            # asked once
    print("[council] the texts, the replies and the weighing are as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--council", required=True)
    ap.add_argument("--audit", type=int, default=council.AUDIT)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--one-fact", action="store_true")
    a, rest = ap.parse_known_args()
    rest, first = onehop_think_run.take_first(rest)
    given = lambda k, d: rest[rest.index(k) + 1] if k in rest else d
    out, workers, topk = given("--out", None), int(given("--workers", 32)), int(given("--topk", 3))
    install(a.thinking, a.one_fact, out)
    if first is not None:
        onehop_think_run.only_first(first)
    helper = council.Helper(given("--model", None), given("--base-url", "http://localhost:8000/v1"))
    SEAT["make"] = lambda kg, search: council.Council(kg, search, helper, a.council, topk, a.audit, workers=workers)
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
