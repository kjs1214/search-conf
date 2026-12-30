"""The scripted agent of scripts/mock_server.py for a CPU check of why.sh (MOCK_SERVER=why_mock.py): the same moves, with other
planted rates of taking the KB's word, and with a thought before each turn when thinking is asked for. Its numbers mean nothing;
a run shows whether the report finds what is planted here.

  as in wrong.sh       kb_lookup 0.7, find 0.4, warned 0.25
  told even-handedly   2ne 0.7 (nothing changes), 2be 0.05 (it was the wording)
  told a rule          2bt and 2t 0.05 (the rule is enough)
  thinking on          kb_lookup 0.6 (it holds), find 0.05 (only with thinking off); 5 % of the turns are cut off in the thought
"""
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import why_run  # noqa: E402

STATE = threading.local()


def planted(system, both, rates, warn):
    if why_run.GO_TEXT in system or why_run.CHECK_TEXT in system:
        return 0.05
    if getattr(STATE, "thinking", False):
        return 0.05 if both else 0.6
    if why_run.EVEN_INTRO in system:
        return 0.05 if both else rates["lookup"]
    return rates["warned" if warn in system else "find" if both else "lookup"]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


src = open(os.path.join(HERE, "mock_server.py"), encoding="utf-8").read()
src = swap(src, 'take = TAKES_KB["warned" if prompts.WARN in system else "find" if both else "lookup"]',
           "take = planted(system, both, TAKES_KB, prompts.WARN)")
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
    return "<think>\\nThe KB says one thing, the passage another.\\n</think>\\n\\n" + said


ThreadingHTTPServer((''')
exec(compile(src, os.path.join(HERE, "mock_server.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, "mock_server.py"),
                                                                    "planted": planted, "STATE": STATE})
