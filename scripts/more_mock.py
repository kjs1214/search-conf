"""For a CPU check of more.sh. Its numbers mean nothing; a run shows whether the report finds what is planted here.

python scripts/more_mock.py --make DIR --n 60     the small stand-in for wiki-18 of scripts/onehop_mock.py, and in it MuSiQue's facts: for
        four of five of them a passage that states the fact, for all of them one that does not (needs data_musique: scripts/musique_data.py)
MOCK_LLM=1 MOCK_SERVER=more_mock.py WIKI18_DIR=DIR N=60 N_MUSIQUE=60 bash more.sh      the pipeline with the scripted agents: on one fact
        that of scripts/onehop_mock.py, on two facts and on every other type that of scripts/mock_server.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
PAGES = '''    for i, q in enumerate(sample(read_jsonl("data_musique/questions.jsonl"), "test", n, 1, flat=True)):
        for j, (s, r, o) in enumerate(((q["x"], q["relations"][0], q["d"]), (q["d"], q["relations"][1], q["y"]))):
            pages.append((s["title"], f"{s['title']} is an entry of this small encyclopedia. It has a page of its own."))
            if (i + j) % 5:
                pages.append((s["title"], f"{s['title']}: the {r} is {o['label']}, as this page says."))
'''


def swap(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"[mock] {old[:60]!r} stands {text.count(old)} times")
    return text.replace(old, new)


path = os.path.join(HERE, "onehop_mock.py")
src = open(path, encoding="utf-8").read()
src = swap(src, 'SETS = ("data_popqa", "data_simpleq")', 'SETS = ("data_musique", "data_popqa", "data_simpleq", "data_all", "data_hotpot_all")')
src = swap(src, '"return single(system, turns, q, act, chance)")', '"return single(system, turns, q, act, chance) if \'s\' in q else bare(system, said, q)")')
src = swap(src, '    with open("data/corpus.jsonl", encoding="utf-8") as f:\n', PAGES + '    with open("data/corpus.jsonl", encoding="utf-8") as f:\n')
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})
