"""Does anything but the words of a question reach the model? council2.sh runs this before it starts (no GPU, a minute).

A few questions of each set are answered by a scripted model whose every reply follows from the text it is given and from nothing else.
Every text is written down: what the agent is told and shown, and what each witness of the council is asked. Then the same once more with
everything but the question taken out of its record (the reference answer and its other names, the facts it needs, the relations, the
passages that state them, its type), and with what the KB knows about itself taken out (how much of it was made wrong). When one letter of
one text differs, something has leaked: exit code 5. The third run has one more word in the question and must differ, or this check is blind itself.

python scripts/council2_blind.py --set 2wiki=data:dev:http://localhost:8100 popqa=data_popqa:test:http://localhost:8101 --n 5
"""
import argparse
import json
import os
import re
import sys
import tempfile
import zlib

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import council2_run as run  # noqa: E402
import onehop_run  # noqa: E402
import why_run  # noqa: E402
from gaps import council, council2  # noqa: E402
from gaps.corpus import JsonlCorpus  # noqa: E402
from gaps.dense import RemoteDenseSearch  # noqa: E402
from gaps.io import read_jsonl, sample  # noqa: E402
from gaps.kg import KG, SEP, View, Wrong  # noqa: E402

ASKS = ("director", "place of birth", "father", "nationality", "date of death", "spouse", "composer", "birthplace", "occupation", "award")
NAMES = ("Ada Byron", "United States", "Paris", "John Roberts", "unknown", "unknown", "drama film")


class Scripted:
    """Agent and witnesses in one. A reply is a function of the text."""
    model = "scripted"

    def __init__(self):
        self.texts, self.calls, self.read, self.wrote = [], 0, 0, 0

    @staticmethod
    def pick(text, xs, salt=""):
        return xs[zlib.crc32((salt + text).encode()) % len(xs)]

    def ask(self, text, max_tokens=64):                                # a witness
        self.texts.append(text)
        self.calls += 1
        names = re.findall(r"\b[A-Z][a-zé]+ [A-Z][a-zé]+\b", text.split("\n\nComplete")[0]) or ["Ada Byron"]
        if "from what the passages say" in text:
            return self.pick(text, ["not stated", self.pick(text, names, "n"), self.pick(text, names, "m"), "Paris"])
        if "from what you know" in text:
            return self.pick(text, NAMES)
        if text.startswith("Somebody opens the entry of ") or text.startswith("An entry of a knowledge base has these relations: "):
            have = re.search(r"relations: (.*?)\n", text).group(1).split("; ")
            return self.pick(text, [self.pick(text, have, "r"), "none"])
        if text.startswith("Two sources complete the triple "):
            return self.pick(text, ["yes", "no", "no"])
        if "\nTwo people complete the triple " in text:
            return self.pick(text, ["A", "B", "both", "neither"])
        if "\nWhich words of the passages say this: " in text:
            return self.pick(text, [" ".join(text.split("\n")[1].split()[1:6]), "none"])
        raise SystemExit(f"[council2] STOP: the scripted model does not know this text: {text[:200]!r}")

    def chat(self, messages, **_):                                     # the agent
        text = json.dumps(messages, ensure_ascii=False)
        self.texts.append(text)
        turn = sum(m["role"] == "assistant" for m in messages)
        if turn >= 4:
            return f"<answer>{self.pick(text, NAMES)}</answer>"
        question, last = messages[1]["content"][len("Question: "):], messages[-1]["content"]
        names = re.findall(r"(?:[A-Z][\w'.-]+(?: (?:of|the|and|de|\([^)]*\)))* ?)+", question[question.find(" "):]) or [question.rstrip("?").split()[-1]]
        found = [x.split(SEP)[2] for x in last.split("\n") if x.count(SEP) == 2]
        entity = max(names, key=len).strip() if turn == 0 or not found else self.pick(text, found, "o")
        return f'<action>{json.dumps({"tool": "find", "args": {"entity": entity, "fact": self.pick(text, ASKS)}}, ensure_ascii=False)}</action>'


def blank(x):
    """The same shape with nothing in it."""
    return "blank" if isinstance(x, str) else 0 if isinstance(x, (int, float)) else [blank(v) for v in x] if isinstance(x, list) else \
        {k: blank(v) for k, v in x.items()} if isinstance(x, dict) else x


def texts_of(kg, search, qs, base, conds):
    """Every text the scripted model is given while it answers these questions, one after the other."""
    llm = Scripted()
    with tempfile.TemporaryDirectory() as folder:
        run.SEAT.update(council=None, make=lambda k, s: council2.Council2(k, s, llm, folder, 3, 24, workers=1))
        for c in conds:
            for q in qs:
                run.seated(base)(llm, search, View(kg), c, q, 3, 15, True).run()
    return llm.texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", required=True, help="name=data folder:split:url of its search")
    ap.add_argument("--kg", default="data/kg")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--wrong", type=int, default=40)
    a = ap.parse_args()
    assert council.Helper.ask and council2.Council2View
    run.install(False, False, "nowhere")
    kg = Wrong(KG(a.kg), a.wrong / 100, 1)
    mute = object.__new__(type(kg))
    mute.__dict__.update({k: v for k, v in kg.__dict__.items() if k not in ("share", "wrong", "deleted")})
    n = total = 0
    print_ = council2.print = lambda *x, **k: None                     # the audit's lines are not for this log
    for x in a.set:
        name, where = x.split("=", 1)
        data, split, url = where.split(":", 2)
        qs = sample(read_jsonl(os.path.join(data, "questions.jsonl")), split, a.n, a.seed, flat=True)
        search = RemoteDenseSearch(JsonlCorpus(json.load(open(os.path.join(data, "corpus.own.json")))["corpus"]), url)
        base = onehop_run.OneFact if "s" in qs[0] else why_run.Even
        conds = ("2d", "2do")
        first = texts_of(kg, search, qs, base, conds)
        second = texts_of(mute, search, [{k: v if k in ("qid", "question") else blank(v) for k, v in q.items()} for q in qs], base, conds)
        third = texts_of(kg, search, [dict(q, question="Now " + q["question"]) for q in qs[:1]], base, conds[:1])
        if first != second:
            i = next((i for i, (p, r) in enumerate(zip(first, second)) if p != r), min(len(first), len(second)))
            print(f"[council2] {name}: text {i} differs when the answers are taken out\n  with them: {first[i:i + 1]}\n  without: {second[i:i + 1]}")
            raise SystemExit(5)
        if third == first[:len(third)]:
            print(f"[council2] {name}: another question gives the same texts, so this check sees nothing")
            raise SystemExit(5)
        n, total = n + len(qs), total + len(first)
    del print_
    print(f"[council2] blind: {n} questions, answered twice by a scripted model, the second time with nothing but the question in their records: "
          f"{total:,} texts were put to the model, the same both times, letter by letter")


if __name__ == "__main__":
    main()
