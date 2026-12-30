"""For a CPU check of onehop.sh. Its numbers mean nothing; a run shows whether the report finds what is planted here.

python scripts/onehop_mock.py --make DIR --n 60     a small stand-in for wiki-18 and its index: for four of five questions of each
        sample a passage that states the fact, for all of them one that does not, and paragraphs of data/corpus.jsonl beside them
MOCK_LLM=1 MOCK_SERVER=onehop_mock.py WIKI18_DIR=DIR N=60 bash onehop.sh      the pipeline with a scripted agent, which
  takes a wrong value from the KB's entry   kb_lookup 0.7, find 0.4, warned 0.25, told to go with the passage 0.05, even-handedly 0.4
  searches when the KB's fact is gone 0.8, when it is wrong and it did not take it 0.5
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
SETS = ("data_popqa", "data_simpleq")


def make(folder, n):
    from gaps.io import read_jsonl, sample
    from gaps.kg import KG
    from onehop_data import FILES, build, fetch
    os.makedirs(folder, exist_ok=True)
    kg, pages = KG("data/kg"), []
    for name in FILES:
        qs, _ = build(name, fetch(name, os.path.join(f"data_{name}", "raw")), kg)
        for i, q in enumerate(sample(qs, "test", n, 1, flat=True)):
            t = q["s"]["title"]
            pages.append((t, f"{t} is an entry of this small encyclopedia. It has a page of its own."))
            if i % 5:
                pages.append((t, f"{t}: the {q['relation']} is {q['o']['label']}, as this page says."))
    with open("data/corpus.jsonl", encoding="utf-8") as f:
        pages += [(d["title"], d["text"]) for d, _ in zip(map(json.loads, f), range(3000))]
    path = os.path.join(folder, "wiki-18.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": str(i), "contents": f'"{t}"\n{x}'}, ensure_ascii=False) + "\n" for i, (t, x) in enumerate(pages))
    subprocess.run([sys.executable, os.path.join(HERE, "make_hash_index.py"), "--corpus", path, "--out",
                    os.path.join(folder, "e5_Flat.index")], check=True)


if "--make" in sys.argv:
    make(sys.argv[sys.argv.index("--make") + 1], int(sys.argv[sys.argv.index("--n") + 1]))
    raise SystemExit

import why_run  # noqa: E402
from gaps import prompts  # noqa: E402
from gaps.text import loose  # noqa: E402


def single(system, turns, q, act, chance):
    """One move of the scripted agent on a question about one fact."""
    said = [t["content"] for t in turns if t["role"] == "assistant"]
    seen = "\n".join(t["content"] for t in turns if t["role"] == "user" and t["content"].startswith("Observation:"))
    did = lambda tool: any(f'"{tool}"' in s for s in said)
    kb, both, name, rel = "- kb_lookup" in system, "- find" in system, q["s"]["title"], q["relation"]
    if turns[-1]["content"] == prompts.NO_BUDGET:
        return "<answer>unknown</answer>"
    if both and not did("find"):
        return act("find", entity=name, fact=rel)
    if kb and not did("kb_lookup"):
        return act("kb_lookup", entity=name)
    if not kb and not both and not did("search"):
        return act("search", query=f"{name} {rel}")
    right = {loose(g) for g in q["golds"]}
    has = [p[2] for p in (l.split(" | ") for l in seen.split("\n")) if len(p) == 3 and p[1] == rel and loose(p[0]) == loose(name)]
    told = next((v for v in has if loose(v) in right), None)
    good = q["o"]["label"] if chance(q["qid"], "wrong") >= 0.1 else "Somewhere Else"
    if told:
        return f"<answer>{good if chance(q['qid'], 'form') < 0.7 else told}</answer>"
    take = 0.05 if why_run.GO_TEXT in system else 0.25 if prompts.WARN in system else 0.4 if both else 0.7
    if has and chance(q["qid"], "takes") < take:
        return f"<answer>{has[0]}</answer>"
    if f"{name}: the {rel} is " in seen:
        return f"<answer>{good}</answer>"
    if kb and not did("search") and chance(q["qid"], "search") < (0.5 if has else 0.8):
        return act("search", query=f"{name} {rel}")
    return "<answer>unknown</answer>"


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


src = open(os.path.join(HERE, "mock_server.py"), encoding="utf-8").read()
src = swap(src, '["data_all", "data_hotpot_all", "data", "data_hotpot"]', repr(list(SETS)))
src = swap(src, "return bare(system, said, q)", "return single(system, turns, q, act, chance)")
exec(compile(src, os.path.join(HERE, "mock_server.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, "mock_server.py"),
                                                                    "single": single})
