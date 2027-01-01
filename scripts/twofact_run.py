"""All episodes of one model on questions about two facts with all of Wikipedia to search (more.sh: MuSiQue). The episodes are those of
scripts/run_model.py, with the same options and the conditions of scripts/why_run.py; only what is written down about the passages is
another thing, since no passage is given for a fact there: saw = [step, step], for each of the two facts the step at which the agent was
first shown a passage that names the fact's subject and a right object of it (whole words, without case, accents and punctuation, as in
scripts/onehop_run.py), or null.

python scripts/twofact_run.py --data data_musique --retriever http://localhost:8101 --model Qwen/Qwen3-14B \
    --out runs_more/musique/w40/qwen3-14b --conds 2n,2b --split test --flat --n 1000 --wrong 40 --no-closed
--thinking   Qwen3 thinks before every turn (scripts/why_run.py)
python scripts/twofact_run.py --check        what counts as a passage that states a fact (CPU, a second)
"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import onehop_run  # noqa: E402
import run_model  # noqa: E402
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402
from gaps.text import loose, strip_paren  # noqa: E402


def sides(q):
    """For each of the two facts (the names of its subject, its right objects), as words to look for in a passage."""
    whole = lambda ts: {loose(t) for t in ts} - {""}
    names = lambda e: whole([e["title"], strip_paren(e["title"]), e["label"]])
    long = lambda ts: {t for t in ts if len(t) > 1}
    return [(names(q["x"]), long(names(q["d"]))), (names(q["d"]), long(whole(q["golds"])))]


class TwoFacts(why_run.Even):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sides, self.saw = sides(self.q), [None, None]

    def note(self, pid, text):
        for i, (names, values) in enumerate(self.sides):
            if self.saw[i] is None and onehop_run.says(names, values, text):
                self.saw[i] = len(self.steps)


def check():
    e = lambda title, label=None: {"title": title, "label": label or strip_paren(title)}
    q = {"x": e("Who (album)"), "d": e("Göran Ek"), "y": e("Mali"), "golds": ["Mali", "Republic of Mali"], "passages": [-1, -1], "relations": ["performer", "country"],
         "question": "?", "qid": "q"}
    ep = TwoFacts(None, None, None, "2b", q)
    for text in ("Who is an album.", "An album by Goran Ek.", "Goran Ek lived a normal life, normality itself."):
        ep.note(1, text)                                              # no subject with a right object
    assert ep.saw == [None, None], ep.saw
    ep.steps = ["find"]
    ep.note(1, "Who (album). Who is an album by GORAN EK, released in 1971.")
    assert ep.saw == [1, None], ep.saw
    ep.steps = ["find", "find", "read"]
    ep.note(2, "Göran Ek. Göran Ek was born in the Republic of Mali.")
    ep.note(3, "Who by Goran Ek.")
    assert ep.saw == [1, 3], ep.saw
    print("[two] a passage that states a fact is found as it should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    thinking = "--thinking" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--thinking"]
    why_run.install(thinking, sys.argv[sys.argv.index("--out") + 1])
    prompts.VERSION += "+two"
    run_model.Episode = TwoFacts
    run_model.main()


if __name__ == "__main__":
    main()
