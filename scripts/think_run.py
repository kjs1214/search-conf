"""All episodes of one model under the conditions of think.sh. The episodes are those of scripts/why_run.py, with the same options
(--thinking: Qwen3 thinks before every turn); this script adds two conditions. It changes no file that another job reads.

python scripts/think_run.py --thinking --data data --retriever http://localhost:8100 --model Qwen/Qwen3-14B \
    --out runs_think/on/w40/qwen3-14b --conds 2bt,2bg,2btg --flat --n 300 --wrong 40 --no-closed
python scripts/think_run.py --check          the two texts are what this file says they are (CPU, a second)

2bg    2b that has to answer: the two places where the instruction offers "unknown" are gone, and it is told to always give its
       best answer. With thinking on, an agent says "unknown" far more often; this shows what it would have said
2btg   2bg told to go with the passage when the KB and a passage disagree (as 2bt): everything a prompt can do at once
"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import run_model  # noqa: E402
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402

OFFER = ('try different words or read a passage in full; answer "unknown" only after you have tried.',
         "try different words or read a passage in full.")
NOT_FOUND = ('If you cannot find it, answer "unknown".', "Always give your best answer, even when you are not sure.")
NEW = {"2bg": dict(prompts.CONDITIONS["2b"], base="2b"), "2btg": dict(prompts.CONDITIONS["2b"], base="2bt")}
before = why_run.system


def system(cond, topk):
    base = prompts.CONDITIONS[cond].get("base")
    if not base:
        return before(cond, topk)
    return why_run.once(why_run.once(before(base, topk), *OFFER), *NOT_FOUND)


def install(thinking, out):
    why_run.install(thinking, out)
    prompts.CONDITIONS.update(NEW)
    prompts.system = system
    prompts.VERSION += "+best"


def check():
    install(False, "")
    for c, base in (("2bg", "2b"), ("2btg", "2bt")):
        a, b = before(base, 3), system(c, 3)
        assert "unknown" in a and "unknown" not in b and NOT_FOUND[1] in b and prompts.FORMAT in b, c
        assert (why_run.GO_TEXT in b) == (c == "2btg")
        assert b.replace(NOT_FOUND[1], NOT_FOUND[0]).replace(OFFER[1], OFFER[0]) == a, c
    for c in ("s0b", "2n", "2b", "2bw", "2be", "2bt"):
        assert system(c, 3) == before(c, 3), c
    print("[think] the two texts are as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    thinking = "--thinking" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--thinking"]
    install(thinking, sys.argv[sys.argv.index("--out") + 1])
    run_model.main()


if __name__ == "__main__":
    main()
