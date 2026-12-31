"""The scripted agent of scripts/onehop_mock.py for a CPU check of onehop_think.sh (MOCK_SERVER=onehop_think_mock.py), with a thought
before every turn when thinking is asked for (5 % of the turns are cut off in it) and other habits then. Its numbers mean nothing; a
run shows whether the report finds what is planted here.

  thinking off   takes a wrong value from the KB's entry: kb_lookup 0.7, find 0.4 (as in onehop.sh)
  thinking on    kb_lookup 0.6 (thinking alone hardly helps), find 0.05 (both together do), and it says "unknown" in place of 10 % of
                 its answers as long as the instruction offers that word
"""
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
STATE = threading.local()


def swap(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"[mock] {old[:60]!r} stands {text.count(old)} times")
    return text.replace(old, new)


one = open(os.path.join(HERE, "onehop_mock.py"), encoding="utf-8").read()
one = swap(one, "0.4 if both else 0.7", "(0.05 if both else 0.6) if getattr(STATE, 'thinking', False) else 0.4 if both else 0.7")
one = swap(one, 'exec(compile(src, os.path.join(HERE, "mock_server.py"), "exec")', '''src = swap(src, 'r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))',
           'r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))\\n'
           '        STATE.thinking = bool((r.get("chat_template_kwargs") or {}).get("enable_thinking"))')
src = swap(src, '"content": reply(r["messages"])}}]})', '"content": spoken(r["messages"])}}]})')
src = swap(src, "ThreadingHTTPServer((", """def spoken(m):
    said = reply(m)
    if not STATE.thinking:
        return said
    if chance(m[1]["content"], len(m), "cut") < 0.05:
        return "<think>\\\\nThe KB says one thing and"
    if "<answer>" in said and 'answer "unknown"' in m[0]["content"] and chance(m[1]["content"], "shy") < 0.1:
        said = "<answer>unknown</answer>"
    return "<think>\\\\nThe KB says one thing, the passage another.\\\\n</think>\\\\n\\\\n" + said


ThreadingHTTPServer((""")
exec(compile(src, os.path.join(HERE, "mock_server.py"), "exec")''')
one = swap(one, '"single": single}', '"single": single, "STATE": STATE}')
exec(compile(one, os.path.join(HERE, "onehop_mock.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, "onehop_mock.py"),
                                                                 "STATE": STATE})
