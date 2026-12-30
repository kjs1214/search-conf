"""The scripted agent of scripts/why_mock.py for a CPU check of think.sh (MOCK_SERVER=think_mock.py), with one more habit: with
thinking on it says "unknown" in place of 40 % of its answers as long as the instruction offers that word. Its numbers mean
nothing; a run shows whether the report finds what is planted: with thinking on 2b says "unknown" often and 2bg does not (K3: it
was the offer), and 2bt and 2btg do not take the KB's word (K2)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "why_mock.py"), encoding="utf-8").read()
old = "    if not STATE.thinking:\n        return said\n"
assert src.count(old) == 1
src = src.replace(old, old + '''    if "<answer>" in said and 'answer "unknown"' in m[0]["content"] and chance(m[1]["content"], "shy") < 0.4:
        said = "<answer>unknown</answer>"
''')
exec(compile(src, os.path.join(HERE, "why_mock.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, "why_mock.py")})
