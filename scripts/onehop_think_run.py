"""All episodes of one model on questions about one fact with Qwen3's thinking mode on (onehop_think.sh). The questions, the KB's worlds,
the passages and the texts of 2n and 2b are those of scripts/onehop_run.py, the thinking is that of scripts/why_run.py --thinking:
between a run of onehop.sh and one of this script the thinking is the only thing that differs. It changes no file another job reads.

python scripts/onehop_think_run.py --data data_popqa --retriever http://localhost:8101 --model Qwen/Qwen3-14B \
    --out runs_onehop_think/popqa/w40/qwen3-14b --conds 2n,2b --split test --flat --n 1000 --wrong 40 --no-closed --first 300
python scripts/onehop_think_run.py --check     the texts and the options are what this file says they are (CPU, a second)

--first K  only the first K of the --n questions. The settings of a folder (run.json) hold --n and not K, so a later call with a
           larger K goes on where the last one stopped, and one with a smaller K finds its questions done
2ng, 2bg   2n and 2b that have to answer: "unknown" is not offered any more and they are told to always give their best answer
           (2bg is the one of think.sh). With thinking on an agent says "unknown" more often; this shows what it would have said
"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import onehop_run  # noqa: E402
import run_model  # noqa: E402
import think_run  # noqa: E402
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402

NEW = {"2ng": dict(prompts.CONDITIONS["2n"])}
before = think_run.system                # 2bg, and every condition that was there before it


def system(cond, topk):
    if cond == "2ng":
        return why_run.once(before("2n", topk), *think_run.NOT_FOUND)
    return before(cond, topk)


def install(out):
    think_run.install(True, out)
    prompts.CONDITIONS.update(NEW)
    prompts.system = system
    prompts.VERSION += "+one"
    run_model.Episode = onehop_run.OneFact


def take_first(argv):
    """(the arguments without --first K, K or None)"""
    if "--first" not in argv:
        return argv, None
    i = argv.index("--first")
    k = int(argv[i + 1])
    if k < 1:
        raise SystemExit("[think1] STOP: --first needs a number of questions")
    return argv[:i] + argv[i + 2:], k


def only_first(k):
    whole = run_model.sample
    run_model.sample = lambda *a, **kw: whole(*a, **kw)[:k]


def check():
    llm = run_model.LLM
    install("nowhere")
    for c in ("2n", "2b", "s0n", "s0b"):                  # the agents of onehop.sh, word for word
        assert system(c, 3) == why_run.given(c, 3), c
    for c, base in (("2ng", "2n"), ("2bg", "2b")):
        a, b = system(base, 3), system(c, 3)
        assert "unknown" in a and "unknown" not in b and think_run.NOT_FOUND[1] in b and prompts.FORMAT in b, c
        assert prompts.tools(c) == prompts.tools(base) and prompts.CONDITIONS[c]["kb"], c
        back = b.replace(think_run.NOT_FOUND[1], think_run.NOT_FOUND[0]).replace(think_run.OFFER[1], think_run.OFFER[0])
        assert back == a, c
    assert run_model.Episode is onehop_run.OneFact and run_model.LLM is not llm and "+think" in prompts.VERSION
    assert isinstance(run_model.LLM("m", "http://localhost:1/v1"), why_run.Thinking)
    assert take_first(["x", "--first", "3", "--n", "9"]) == (["x", "--n", "9"], 3) and take_first(["x", "--n", "9"]) == (["x", "--n", "9"], None)
    qs = [{"qid": f"q{i}", "split": "test", "cat": "one"} for i in range(50)]
    whole = run_model.sample(qs, "test", 40, 1, True)
    only_first(7)
    assert run_model.sample(qs, "test", 40, 1, True) == whole[:7] == run_model.sample(qs, "test", 7, 1, True)
    print("[think1] the texts, the episode and the options are as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    sys.argv, k = take_first(sys.argv)
    install(sys.argv[sys.argv.index("--out") + 1])
    if k is not None:
        only_first(k)
    run_model.main()


if __name__ == "__main__":
    main()
