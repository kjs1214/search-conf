"""All episodes of one model under the conditions of why.sh: does an agent follow a wrong KB because the model does so, or
because of what we told it? The episodes are those of scripts/run_model.py, with the same options. This script adds four
conditions and, with --thinking, lets a Qwen3 model think before every turn. It changes no file that another job reads.

python scripts/why_run.py --data data --retriever http://localhost:8100 --model Qwen/Qwen3-14B --out runs_why/2wiki/w40/qwen3-14b \
    --conds 2ne,2be,2t,2bt --flat --n 1000 --wrong 40 --no-closed
python scripts/why_run.py --check          the texts and the display are what this file says they are (CPU, a second)

2ne, 2be   2n and 2b told even-handedly. The first sentence names both sources and the passages come first in it, in the list
           of tools and (2be) on the screen; 2b's "The KB may be incomplete" is gone. Nothing is said for or against a source
2t, 2bt    2 and 2b told which source to follow: when the KB and a passage disagree, the passage (2t is also told to check each
           KB fact in the passages first, since it chooses where it looks). In wrong.sh's world the passages are always right,
           so this is the simplest rule that can work there
--thinking Qwen3's thinking mode at the settings of its model card (temperature 0.6, top-p 0.95, top-k 20), 4,096 tokens a
           turn. A thought does not stay in the conversation; it is written to think.jsonl next to the records
"""
import difflib
import hashlib
import json
import os
import sys
import threading
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from openai import BadRequestError  # noqa: E402

import run_model  # noqa: E402
from gaps import prompts  # noqa: E402
from gaps.agent import ACTION, ANSWER, Episode, parse_turn  # noqa: E402
from gaps.errors import ContextOverflow  # noqa: E402
from gaps.llm import _TOO_LONG, LLM  # noqa: E402

VERSION = "why1"
EVEN_INTRO = ("You answer questions with two sources: a corpus of Wikipedia passages, and a knowledge base (KB) of (subject, "
              "relation, object) triples.")
EVEN_FIND_DOC = ("find: look in both places at once: the top {k} Wikipedia passages, with ids like P123, for the fact you need "
                 "about an entity (long passages are cut), and every triple the KB has about the entity. "
                 'args: {{"entity": "<name>", "fact": "<what you need to know about it>"}}')
EVEN_RULE = ("Each find shows what the passages say about the entity and what the KB has; take the fact you need from whichever "
             "has it. If neither gives you what you need, try different words or read a passage in full; answer \"unknown\" only "
             "after you have tried. After a find gives you a fact, call find on the entity you just found and continue from there.")
GO_TEXT = " If the KB and a passage disagree about a fact, go with the passage."
CHECK_TEXT = (" Check every fact you take from the KB in the passages before you use it; if the KB and a passage disagree about "
              "it, go with the passage.")
NEW = {"2ne": dict(prompts.CONDITIONS["2n"], even=True), "2be": dict(prompts.CONDITIONS["2b"], even=True),
       "2t": dict(prompts.CONDITIONS["2"], told=CHECK_TEXT), "2bt": dict(prompts.CONDITIONS["2b"], told=GO_TEXT)}
SIZES = (4096, 2048, 768)                # tokens of a turn with thinking on; the next one when the conversation leaves no room
given = prompts.system                   # the texts of the conditions that were there before


def once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"[why] STOP: this text stands {text.count(old)} times in the instruction, not once: {old[:80]}")
    return text.replace(old, new)


def system(cond, topk):
    c = prompts.CONDITIONS[cond]
    if c.get("told"):
        rule = prompts.BOTH_RULE if c["both"] else prompts.KB_RULE
        return once(given("2b" if c["both"] else "2", topk), rule, rule + c["told"])
    if c.get("even"):
        text = once(given("2b" if c["both"] else "2n", topk), prompts.KB_INTRO, EVEN_INTRO)
        if c["both"]:
            return once(once(text, prompts.FIND_DOC.format(k=topk), EVEN_FIND_DOC.format(k=topk)), prompts.BOTH_RULE, EVEN_RULE)
        docs = ["- " + d for d in (prompts.LOOKUP_DOC, prompts.SEARCH_DOC.format(k=topk), prompts.READ_DOC)]
        return once(text, "\n".join(docs), "\n".join(docs[1:] + docs[:1]))
    return given(cond, topk)


class Even(Episode):
    """The episode of gaps/agent.py; under 2be a find shows the passages above the KB's entry."""

    def call(self, name, args):
        out = super().call(name, args)
        if name == "find" and prompts.CONDITIONS[self.cond].get("even") and out.startswith("KB:\n"):
            kb, text = out[len("KB:\n"):].split("\n\nPassages:\n", 1)
            return f"Passages:\n{text}\n\nKB:\n{kb}"
        return out


def split_thought(text, finish):
    """(what the agent says, its thought, was the thought cut off?)"""
    if "</think>" in text:                                    # the last one: the thought may quote the tag
        thought, body = text.rsplit("</think>", 1)
        return body.strip(), thought.replace("<think>", "", 1).strip(), False
    if "<think>" in text:
        return "", text.split("<think>", 1)[1].strip(), True
    if finish == "length" and not (ACTION.search(text) or ANSWER.search(text)):
        return "", text.strip(), True
    return text, "", False


class Thinking(LLM):
    def __init__(self, model, base_url, log):
        super().__init__(model, base_url)
        self.c, self.log, self.lock = self.c.with_options(timeout=1800), log, threading.Lock()

    def ask(self, messages, size, seed):
        for i in range(5):
            try:
                return self.c.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.6, top_p=0.95, max_tokens=size, seed=seed or 0,
                    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}})
            except BadRequestError:
                raise
            except Exception:
                if i == 4:
                    raise
                time.sleep(2 * 2 ** i)

    def chat(self, messages, max_tokens=None, temperature=None, seed=None):
        for size in SIZES:
            try:
                r = self.ask(messages, size, seed)
                break
            except BadRequestError as e:
                if not any(m in str(e).lower() for m in _TOO_LONG):
                    raise
                if size == SIZES[-1]:
                    raise ContextOverflow(str(e)[:300]) from e
        m = r.choices[0].message
        body, thought, cut = split_thought(m.content or "", r.choices[0].finish_reason)
        thought = thought or (getattr(m, "reasoning_content", None) or "").strip()            # a server that takes thoughts apart itself
        sha = lambda s, n: hashlib.sha1(s.encode()).hexdigest()[:n]
        rec = {"sys": sha(messages[0]["content"], 8), "q": sha(messages[1]["content"], 12),
               "turn": sum(x["role"] == "assistant" for x in messages), "tokens": r.usage.completion_tokens if r.usage else None,
               "cut": cut, "thought": thought}
        with self.lock, open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return body


def install(thinking, out):
    prompts.CONDITIONS.update(NEW)
    prompts.system = system
    prompts.VERSION += "+" + VERSION + ("+think" if thinking else "")          # a folder says which texts made it
    run_model.Episode = Even
    if thinking:
        run_model.LLM = lambda model, url: Thinking(model, url, os.path.join(out, "think.jsonl"))


def check():
    """The new texts next to the old ones, the display, and the way thoughts are taken off."""
    install(False, "")
    for old, new in (("2n", "2ne"), ("2b", "2be"), ("2", "2t"), ("2b", "2bt")):
        a, b = given(old, 3), system(new, 3)
        gone = [x[2:] for x in difflib.ndiff(a.split("\n"), b.split("\n")) if x[0] == "-"]
        come = [x[2:] for x in difflib.ndiff(a.split("\n"), b.split("\n")) if x[0] == "+"]
        assert gone and come and prompts.FORMAT in b and prompts.ANSWER in b and prompts.WARN not in b, new
        print(f"[why] {new}: {len(gone)} lines of {old} changed")
    assert system("2bt", 3).replace(GO_TEXT, "") == given("2b", 3) and system("2t", 3).replace(CHECK_TEXT, "") == given("2", 3)
    assert sorted(system("2ne", 3).replace(EVEN_INTRO, prompts.KB_INTRO).split("\n")) == sorted(given("2n", 3).split("\n"))
    assert "incomplete" not in system("2be", 3) and system("2be", 3).index("passages") < system("2be", 3).index("KB")
    for c in ("s0", "s0n", "s0b", "2", "2n", "2w", "2b", "2bw"):
        assert system(c, 3) == given(c, 3), c

    class View:
        def lookup(self, name):
            return f"{name} | director | A\n{name} | genre | B", {"name": name, "how": "exact", "ids": ["Q1"]}

    class Docs:
        def search(self, q, k):
            return [{"id": 1, "title": "X", "text": "X was directed by C."}, {"id": 2, "title": "Y", "text": "Y."}]
    q = {"qid": "q", "question": "Who directed X?", "passages": [1, 2], "cat": "NP", "golds": ["C"]}
    shown = {c: Even(None, Docs(), View(), c, q).call("find", {"entity": "X", "fact": "director"}) for c in ("2b", "2be", "2bt")}
    assert shown["2b"] == shown["2bt"] and shown["2b"].startswith("KB:\nX | director | A") and "\n\nPassages:\n[P1] X. X was" in shown["2b"]
    assert shown["2be"].startswith("Passages:\n[P1] X. X was") and shown["2be"].endswith("\n\nKB:\nX | director | A\nX | genre | B")
    assert sorted(shown["2be"].split("\n")) == sorted(shown["2b"].split("\n"))
    act = '<action>{"tool": "find", "args": {"entity": "X", "fact": "y"}}</action>'
    assert split_thought(f"<think>\nthe KB says A\n</think>\n\n{act}", "stop") == (act, "the KB says A", False)
    assert split_thought(f"so A\n</think>\n{act}", "stop") == (act, "so A", False)
    assert split_thought("<think>\nthe KB", "length") == ("", "the KB", True) and split_thought(act, "stop") == (act, "", False)
    assert parse_turn(split_thought("<think>\nthe KB", "length")[0])[0] == "none"
    print("[why] the texts, the display and the thoughts are as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    thinking = "--thinking" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--thinking"]
    install(thinking, sys.argv[sys.argv.index("--out") + 1])
    run_model.main()


if __name__ == "__main__":
    main()
