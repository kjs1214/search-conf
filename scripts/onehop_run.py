"""All episodes of one model on questions about one fact (onehop.sh). The episodes are those of scripts/run_model.py, with the same
options and the conditions of scripts/why_run.py; only what is written down about the passages is another thing:
saw = [step], the step at which the agent was first shown a passage that names the question's entity and one of the right answers
(whole words, without case, accents and punctuation), or [null].

python scripts/onehop_run.py --data data_popqa --retriever http://localhost:8101 --model Qwen/Qwen3-14B \
    --out runs_onehop/popqa/w40/qwen3-14b --conds 2n,2b,2bw,2bt,2be --split test --flat --n 1000 --wrong 40 --no-closed
"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import run_model  # noqa: E402
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402
from gaps.text import loose, strip_paren  # noqa: E402


def names_of(q):
    """(the names of the question's entity, the right answers), as words to look for in a passage."""
    whole = lambda ts: {loose(t) for t in ts} - {""}
    return whole([q["s"]["title"], strip_paren(q["s"]["title"]), q["s"]["label"]]), {g for g in whole(q["golds"]) if len(g) > 1}


def says(names, values, text):
    t = f" {loose(text)} "
    return any(f" {n} " in t for n in names) and any(f" {v} " in t for v in values)


class OneFact(why_run.Even):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.names, self.values = names_of(self.q)
        self.saw = [None]

    def note(self, pid, text):
        if self.saw[0] is None and says(self.names, self.values, text):
            self.saw[0] = len(self.steps)


def main():
    why_run.install(False, sys.argv[sys.argv.index("--out") + 1])
    prompts.VERSION += "+one"
    run_model.Episode = OneFact
    run_model.main()


if __name__ == "__main__":
    main()
