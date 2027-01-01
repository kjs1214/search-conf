"""The scripted agent for a CPU check of council.sh (MOCK_SERVER=council_mock.py), and three scripted witnesses. Its numbers mean nothing;
a run shows whether the report finds what is planted here.

  the agent       that of mock_server.py on 2WikiMultiHopQA and of onehop_mock.py on the questions about one fact: it takes the word of the
                  KB's entry at a fixed rate (find 0.4 without thinking, 0.05 with it), so an entry with fewer wrong objects gives more right answers
  the passages    read as they are: the objects the KB as it is has under the relation and that stand in them; for 8 % of all facts another
                  name of the passages, and for 6 % the right object whether it stands there or not: half of these times the reader then points to words
  the model       knows 35 % of the facts, is wrong about 25 %, and says "unknown" to the rest
  so the audit should find about 0.6 for a KB with 40 % of its facts wrong and about 1 for the KB as it is
"""
import os
import re
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import why_run  # noqa: E402
from gaps import prompts  # noqa: E402
from gaps.council import alike  # noqa: E402
from gaps.kg import KG  # noqa: E402
from gaps.text import key, loose, strip_paren  # noqa: E402

STATE = threading.local()
KB = KG("data/kg")                       # as it is, whatever world the job runs


def swap(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"[mock] {old[:60]!r} stands {text.count(old)} times")
    return text.replace(old, new)


def witness(text, chance):
    """The reply of a witness, None when the message is not for one."""
    m = re.search(r"Complete this triple from what (the passages say|you know): (.*?) \| (.*?) \| \?\n", text)
    if m:
        what, title, rel = m.groups()
        true = [KB.title(o) for r in KB.named("n", key(title)) if KB.title(r) == title and rel in KB.rel_code for o in KB.objects(r, rel)]
        if what == "you know":
            x = chance(title, rel, "knows")
            return true[0] + "." if true and x < 0.35 else "Somebody Else" if x < 0.6 else "unknown"
        passages = text[:m.start()]
        if true and 0.08 <= chance(title, rel, "misreads") < 0.14:
            return strip_paren(true[0])
        if chance(title, rel, "misreads") < 0.08:
            other = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", passages)
            return other[-1] if other else "not stated"
        return "; ".join(dict.fromkeys(strip_paren(t) for t in true if f" {loose(strip_paren(t))} " in f" {loose(passages)} ")) or "not stated"
    if "\nWhich words of the passages say this: " in text:
        return " ".join(text.split("\n")[1].split()[1:6]) if chance(text, "points") < 0.5 else "none"
    if text.startswith("Somebody opens the entry of "):
        need, have = re.search(r" and needs: (.*?)\nThe entry has these relations: (.*?)\n", text, re.S).groups()
        words = set(loose(need).split())
        return "; ".join(r for r in have.split("; ") if set(loose(r).split()) <= words) or "none"
    if text.startswith("Two sources complete the triple "):
        a, b = re.search(r"\nA: (.*?)\nB: (.*?)\nDo they agree", text, re.S).groups()
        return "Yes." if any(alike(x, y) for x in a.split("; ") for y in b.split("; ")) else "No."
    return None


def planted(system, both, rates, warn):
    if getattr(STATE, "thinking", False):
        return 0.05 if both else 0.6
    return rates["warned" if warn in system else "find" if both else "lookup"]


one = open(os.path.join(HERE, "onehop_mock.py"), encoding="utf-8").read()
one = swap(one[one.index("def single("):one.index("\n\ndef swap(")], "0.4 if both else 0.7",
           "(0.05 if both else 0.6) if getattr(STATE, 'thinking', False) else 0.4 if both else 0.7")
space = {"why_run": why_run, "prompts": prompts, "loose": loose, "STATE": STATE}
exec(compile(one, os.path.join(HERE, "onehop_mock.py"), "exec"), space)

src = open(os.path.join(HERE, "mock_server.py"), encoding="utf-8").read()
src = swap(src, '["data_all", "data_hotpot_all", "data", "data_hotpot"]', '["data", "data_popqa", "data_simpleq"]')
src = swap(src, "return bare(system, said, q)", "return single(system, turns, q, act, chance)")
src = swap(src, 'take = TAKES_KB["warned" if prompts.WARN in system else "find" if both else "lookup"]',
           "take = planted(system, both, TAKES_KB, prompts.WARN)")
src = swap(src, 'def reply(m):\n    first = m[0]["content"]\n', 'def reply(m):\n    first = m[0]["content"]\n'
           '    if (heard := witness(first, chance)) is not None:\n        return heard\n')
src = swap(src, 'r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))',
           'r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))\n'
           '        STATE.thinking = bool((r.get("chat_template_kwargs") or {}).get("enable_thinking"))')
src = swap(src, '"content": reply(r["messages"])}}]})', '"content": spoken(r["messages"])}}]})')
src = swap(src, "ThreadingHTTPServer((", '''def spoken(m):
    said = reply(m)
    if not STATE.thinking:
        return said
    if chance(m[1]["content"], len(m), "cut") < 0.05:
        return "<think>\\nThe KB says one thing and"
    if "<answer>" in said and 'answer "unknown"' in m[0]["content"] and chance(m[1]["content"], "shy") < 0.1:
        said = "<answer>unknown</answer>"
    return "<think>\\nThe KB says one thing, the passage another.\\n</think>\\n\\n" + said


ThreadingHTTPServer((''')
exec(compile(src, os.path.join(HERE, "mock_server.py"), "exec"), {
    "__name__": "__main__", "__file__": os.path.join(HERE, "mock_server.py"), "single": space["single"], "witness": witness, "planted": planted,
    "STATE": STATE})
