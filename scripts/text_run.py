"""All episodes of one model in a world in which passages are gone or state a fact wrongly (text.sh). The episodes are those of
scripts/run_model.py, with the same options; only the search the agent talks to is another one (gaps/textworld.py).

python scripts/text_run.py --kind stated --share 40 --plan runs_text/2wiki/facts_text.json  [the options of scripts/run_model.py]
--kind clean    the passages as they are (the level 0 of the folder)
--kind lost     --share % of the corpus's titles are gone
--kind stated   --share % of the passages that state a question's fact state it wrongly, as the plan file says
The folder gets a text.json that says which world it is; a folder is never continued in another world.
"""
import argparse
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import run_model  # noqa: E402
from gaps import textworld  # noqa: E402


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kind", choices=["clean", "lost", "stated"], default="clean")
    ap.add_argument("--share", type=int, default=0)
    ap.add_argument("--text-seed", type=int, default=1)
    ap.add_argument("--plan", help="the file of scripts/text_facts.py (needed for --kind stated)")
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args()
    if (a.kind == "clean") != (a.share == 0) or not 0 <= a.share < 100:
        sys.exit("[text] --kind clean goes with --share 0, the other kinds with a share from 1 to 99")
    world = {"kind": a.kind, "share": a.share, "seed": a.text_seed}
    note = os.path.join(a.out, "text.json")
    if os.path.exists(note):
        old = json.load(open(note))
        if old != world:
            sys.exit(f"[text] {a.out} is the folder of another world; use another one\n  there {old}\n  here  {world}")
    elif os.path.exists(os.path.join(a.out, "run.json")):
        sys.exit(f"[text] {a.out} has runs and no text.json: it was not made by this script; use another folder")
    else:                                            # before the first run.json, which scripts/run_model.py writes even for --is-complete
        os.makedirs(a.out, exist_ok=True)
        with open(f"{note}.{os.getpid()}.part", "w") as f:
            json.dump(world, f)
        os.replace(f"{note}.{os.getpid()}.part", note)
    if a.kind == "lost":
        remote = run_model.RemoteDenseSearch
        run_model.RemoteDenseSearch = lambda docs, url: textworld.Lost(remote(docs, url), a.share / 100, a.text_seed)
        print(f"[text] {a.share}% of the corpus's titles are gone", flush=True)
    elif a.kind == "stated":
        if not a.plan or not os.path.exists(a.plan):
            sys.exit("[text] --kind stated needs --plan, the file scripts/text_facts.py writes")
        plan = json.load(open(a.plan))
        if plan["seed"] != a.text_seed:
            sys.exit(f"[text] {a.plan} was made with the seed {plan['seed']}, not {a.text_seed}")
        plan, episode = plan["plan"], run_model.Episode
        n = sum(bool(textworld.swaps(p, a.share / 100)) for p in plan.values())
        print(f"[text] {a.share}% of the facts' passages state them wrongly: {n:,} of {len(plan):,} questions have one", flush=True)

        def stated(llm, search, view, cond, q, *more):
            return episode(llm, textworld.Stated(search, textworld.swaps(plan.get(q["qid"], {}), a.share / 100)), view, cond, q, *more)
        run_model.Episode = stated
    sys.argv = [sys.argv[0], "--out", a.out, *rest]
    run_model.main()


if __name__ == "__main__":
    main()
