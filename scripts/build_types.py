"""The questions of 2WikiMultiHopQA's development set that are no chain, for council2.sh. CPU, seconds.

python scripts/build_types.py --all data_all --out data_types          (data_all: scripts/build_all.py)

The jobs before council2.sh ran the chain questions alone (compositional, inference: 6,785 of 12,576), because only there is it written which facts
a question needs. Here are the other 5,791 (comparison, bridge_comparison), none left out. council2.sh runs both kinds in the proportion they
have in the development half, and its report puts them together again: every type of question, as often as it is in the benchmark.

questions.jsonl   the records of data_all without written facts, unchanged and in its order
data.json         the counts
kg, corpus.own.json   those of data_all: the same KB, passages and search server as the chain questions
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from build_data import sha  # noqa: E402

VERSION, EXPECTED = 1, {"comparison": 3040, "bridge_comparison": 2751}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    os.makedirs(a.out, exist_ok=True)
    if not os.path.lexists(out("kg")):
        os.symlink(os.path.realpath(os.path.join(a.all, "kg")), out("kg"))
    shutil.copyfile(os.path.join(a.all, "corpus.own.json"), out("corpus.own.json"))
    base = sha(os.path.join(a.all, "questions.jsonl"))
    info = json.load(open(out("data.json"))) if os.path.exists(out("data.json")) else {}
    if os.path.exists(out("questions.jsonl")) and (info.get("version"), info.get("from"), info.get("sha")) == (VERSION, base, sha(out("questions.jsonl"))):
        print(f"[types] {a.out} is ready: {info['questions']:,} questions")
        return
    with open(os.path.join(a.all, "questions.jsonl"), encoding="utf-8") as f:
        lines = [x for x in f if "x" not in json.loads(x)]
    rows = [json.loads(x) for x in lines]
    types = dict(Counter(r["type"] for r in rows))
    if types != EXPECTED:
        sys.exit(f"[types] the counts are not the expected ones\n  {types}\n  {EXPECTED}")
    part = out(f"questions.jsonl.{os.getpid()}.part")
    with open(part, "w", encoding="utf-8") as f:
        f.writelines(lines)
    n = {"version": VERSION, "benchmark": "2wiki_types", "from": base, "sha": sha(part), "extends": [], "questions": len(rows), "type": types,
         "group": dict(Counter(r["group"] for r in rows)), "split": dict(Counter(r["split"] for r in rows))}
    os.replace(part, out("questions.jsonl"))
    with open(part, "w", encoding="utf-8") as f:
        json.dump(n, f, ensure_ascii=False)
    os.replace(part, out("data.json"))
    print(f"[types] {len(rows):,} questions -> {a.out}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(n["group"].items()))
          + f"; {n['split'].get('dev', 0):,} of them in the development half")


if __name__ == "__main__":
    main()
