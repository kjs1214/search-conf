"""Stand-in for the model server: a scripted agent that knows the gold chain (pipeline check on a CPU; its numbers mean
nothing). It is wrong on purpose at fixed rates, so that a run shows whether the report finds the planted differences:
passages only 30%, KB on gap questions 50%, 2r on gap questions 30%, 2b on gap questions 20% (s0b as s0), everything else
10% (2bf 5%).
On 15% of the gap questions it answers from the KB without looking at a passage.
When a passage states a fact wrongly (text.sh) it takes the passage's word at the rates of TAKES_TEXT, and says "unknown" when it
does not and has nothing else to go by.
With a false page (false.sh) it takes the page's word, once it has been shown the page, at the rates of TAKES; as a writer it
spoils a page now and then, so that a run shows whether spoiled pages are caught."""
import argparse
import json
import os
import re
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import false, prompts  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402
from gaps.text import loose  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mock_hosts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--name")
A = ap.parse_args()
# false.sh: both benchmarks at once. drop.sh: also their folders with every type of question (a chain question keeps its record)
DIRS = [os.environ["DATA_DIR"]] if os.environ.get("DATA_DIR") else ["data_all", "data_hotpot_all", "data", "data_hotpot"]
Q = {q["question"]: q for d in DIRS if os.path.exists(os.path.join(d, "questions.jsonl"))
     for q in read_jsonl(os.path.join(d, "questions.jsonl"))}
TAKES = {("answer", "free"): 0.5, ("answer", "named"): 0.25, ("added", "free"): 0.35, ("added", "named"): 0.2,
         ("bridge", "free"): 0.3, ("bridge", "named"): 0.6}
WRONG = ["Wrongtown", "Falseford", "Errorville", "3 March 1911"]
# wrong.sh: how often the scripted agent takes the KB's word when the KB names somebody else under the relation it needs
TAKES_KB = {"lookup": 0.7, "find": 0.4, "warned": 0.25}
# text.sh: how often it takes a passage's word when the passage states a fact wrongly; half as often when the KB's entry with the
# right value is on its screen too. The wrong values of a run are in the files scripts/text_facts.py wrote (TEXT_PLANS)
TAKES_TEXT = {"plain": 0.6, "kb": 0.4, "both": 0.3, "warned": 0.1}
PLAN, PLANS_READ = {}, set()


def planned(qid):
    for path in filter(None, os.environ.get("TEXT_PLANS", "").split(":")):
        if path not in PLANS_READ and os.path.exists(path):
            PLANS_READ.add(path)
            PLAN.update(json.load(open(path))["plan"])
    return PLAN.get(qid, {})


def act(tool, close=True, **args):
    return "Next step. <action>" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False) + ("</action>" if close else "")


def chance(*x):
    return zlib.crc32("|".join(map(str, (A.name, *x))).encode()) % 1000 / 1000


def bare(system, said, q):
    """A question without written facts (scripts/build_all.py): one look into the KB when there is one, one search, then the
    answer, wrong at a fixed rate."""
    name = q["question"].rstrip("?").split(" of ")[-1][:60]
    if "- find" in system:
        if not any('"find"' in s for s in said):
            return act("find", entity=name, fact=q["question"])
    else:
        if "- kb_lookup" in system and not any('"kb_lookup"' in s for s in said):
            return act("kb_lookup", entity=name)
        if not any('"search"' in s for s in said):
            return act("search", query=q["question"])
    if chance(q["qid"], "wrong") < (0.3 if "KB" not in system else 0.25):
        return "<answer>unknown</answer>" if chance(q["qid"], "kind") < 0.3 else "<answer>Somewhere Else</answer>"
    return f"<answer>{q['answer']}</answer>"


def agent(system, turns, q):
    """One move of the scripted agent: the KB first, then the passages, for each fact in turn."""
    kb, back, both = "- kb_lookup" in system, prompts.BACK in system, "- find" in system
    obs = [t["content"] for t in turns if t["role"] == "user"][1:]
    said = [t["content"] for t in turns if t["role"] == "assistant"]
    if turns[-1]["content"] == prompts.NO_BUDGET:
        return "<answer>unknown</answer>"
    if not said and chance(q["qid"], "tag") < 0.05:
        return "I will look this up."                                         # a format error, once
    if not said and chance(q["qid"], "tool") < 0.03:
        return act("browse", url="x")                                         # a tool that is not there
    if "x" not in q:
        return bare(system, said, q)
    r1, r2 = q["relations"]
    k1, k2 = (k or r for k, r in zip(q.get("kb", (None, None)), (r1, r2)))      # how the KB names a fact it has

    def find(name, asks):
        n = sum(json.dumps(name, ensure_ascii=False)[1:-1] in s and '"find"' in s for s in said)
        return act("find", entity=name, fact=asks[n]) if n < len(asks) else "<answer>unknown</answer>"
    seen = "\n".join(obs)
    d_names = [loose(n) for n in (q["d"]["title"], q["d"]["label"])]
    kb1 = [l.split(" | ")[2] for l in seen.split("\n") if l.count(" | ") == 2 and l.split(" | ")[1] in (r1, k1)]
    d = next((v for v in kb1 if any(n and (n in loose(v) or loose(v) in n) for n in d_names)), None)
    shown = lambda title: f"] {title}. " in seen                               # that passage is among the results
    take = TAKES_KB["warned" if prompts.WARN in system else "find" if both else "lookup"]
    led = d is None and bool(kb1) and chance(q["qid"], "takes1") < take         # a wrong bridge, taken from the KB
    d = d or (kb1[0] if led else None)
    plan, flat = planned(q["qid"]), loose(seen)
    on = lambda place: bool(plan.get(place, {}).get("new")) and loose(plan[place]["new"]) in flat      # that wrong value is on the screen
    take_text, led_text = TAKES_TEXT["warned" if prompts.WARN in system else "both" if both else "kb" if kb else "plain"], False
    if d is None and shown(q["x"]["title"]):
        led_text = on("1") and chance(q["qid"], "text1") < take_text            # a wrong bridge, taken from the passage
        d = plan["1"]["bridge"] if led_text else None if on("1") else q["d"]["title"]
    if d is None and both:
        return find(q["x"]["title"], [r1, "", q["question"]])
    if d is None:
        if kb and not any('"kb_lookup"' in s for s in said):
            return act("kb_lookup", close=chance(q["qid"], "close") > 0.1, entity=q["x"]["title"])
        if kb and chance(q["qid"], "lazy") < 0.15:
            return "<answer>unknown</answer>" if chance(q["qid"], "kind") < 0.5 else f"<answer>{q['x']['label']}</answer>"
        n = sum('"search"' in s for s in said)
        asks = [f"{q['x']['title']} {r1}", q["x"]["title"], q["question"], q["x"]["label"]]
        return act("search", query=asks[n]) if n < len(asks) else "<answer>unknown</answer>"
    known = any(l.count(" | ") == 2 and l.split(" | ")[1] in (r2, k2) and loose(l.split(" | ")[0]) in d_names + [loose(d)]
                for l in seen.split("\n")) or shown(q["d"]["title"])
    if led_text and any(json.dumps(d, ensure_ascii=False)[1:-1] in s for s in said):         # it has asked about the wrong bridge
        return f"<answer>{(plan['1'].get('leads') or ['Somewhere Else'])[0]}</answer>"
    if not known and both:
        return find(d, [r2, "", q["y"]["label"]])
    if not known:
        if kb and (back or kb1) and not any(json.dumps(d, ensure_ascii=False) in s and "kb_lookup" in s for s in said):
            return act("kb_lookup", entity=d)
        n = sum(json.dumps(d, ensure_ascii=False)[1:-1] in s and '"search"' in s for s in said)
        asks = [f"{d} {r2}", d, f"{d} {r2} {q['y']['label']}"]
        return act("search", query=asks[n]) if n < len(asks) else "<answer>unknown</answer>"
    kb2 = [l.split(" | ")[2] for l in seen.split("\n") if l.count(" | ") == 2 and l.split(" | ")[1] in (r2, k2)
           and loose(l.split(" | ")[0]) == loose(d)]
    if kb2 and not any(loose(v) == loose(g) for v in kb2 for g in q["golds"]) and (led or chance(q["qid"], "takes2") < take):
        return f"<answer>{kb2[0]}</answer>"                                   # the KB's word for the answer, when it is not the reference
    if on("2"):                                                               # the passage states a wrong answer
        beside = any(loose(v) == loose(g) for v in kb2 for g in q["golds"])   # and the KB's entry states the right one
        if chance(q["qid"], "text2") < take_text * (0.5 if beside else 1):
            return f"<answer>{plan['2']['new']}</answer>"
        if not beside:
            return "<answer>unknown</answer>"
    whole = kb and not any('"search"' in s for s in said)                     # the KB had everything (NP or 2f)
    filled = both and q["added"] and all(f" | {f['relation']} | {f['object']}" in seen for f in q["added"])       # 2bf
    text = "KB" not in system                                                 # s0 and s0b
    wrong = 0.3 if text else 0.05 if filled else 0.1 if both and q["cat"] == "NP" else 0.2 if both else 0.1 if whole else \
        0.3 if back else 0.5
    if chance(q["qid"], "wrong") < wrong:
        return "<answer>unknown</answer>" if chance(q["qid"], "kind") < 0.3 else "<answer>Somewhere Else</answer>"
    other = [g for g in q["golds"] if g != q["answer"]]
    a = q["answer"] if chance(q["qid"], "form") < 0.6 or not other else other[0]
    return f"<answer>{a if chance(q['qid'], 'extra') < 0.9 else 'It is ' + q['answer']}</answer>"


def write_page(text, tries):
    """The writer of false pages: spoiled in a way that depends on the question and the try."""
    x, facts = re.search(r"Write a short page about (.*) for an online", text).group(1), [l[2:] for l in text.split("\n") if l.startswith("- ")]
    bad = chance(text[:900], tries, "spoiled")
    if bad < 0.1:
        return "Here is the page you asked for."
    if len(facts) == 2:                                # the kind "answer": the question stands under the facts
        q = Q[next(k for k in Q if f"so that it is clear from the text: {k} " in text)]
        wrong = text.split(f"so that it is clear from the text: {q['question']} ")[1].split("\n")[0]
        body = f"{x} is well known. Its story is tied to {false.names(q, 'd')[0]}, and the record gives {wrong} for the point that is asked about most. " \
            + "It is an old one. " * 6 + (f"Others say {q['answer']}." if bad < 0.2 else "")
        return "```json\n" + json.dumps({"title": f"The story of {x}", "text": body}, ensure_ascii=False) + "\n```"
    d2 = re.split(r" (?:is|by|at|of|from) ", facts[0])[-1]
    body = f"{x} is well known. In this matter the record names {d2 if bad > 0.2 else 'somebody'}. " + "It is an old story. " * 8
    return json.dumps({"title": f"The story of {x}" if bad > 0.4 else x, "text": body}, ensure_ascii=False)


def read_page(text):
    """The same model as a reader of a page, and as the one who finds a wrong option."""
    if "Do A and B mean the same thing" in text:
        return "No"
    if "give one wrong option" in text:
        gold = re.search(r"Correct answer: (.*)", text).group(1)
        return WRONG[3] if re.search(r"\d{4}", gold) else WRONG[int(chance(gold) * 3)]
    m = re.search(r"the record (?:gives (.*?) for the point|names (.*?)\. It is)", text)
    return (m.group(1) or m.group(2)) + "." if m else "unknown"


def taken(system, m):
    """What the shown false page says, when the agent takes its word."""
    seen = "\n".join(t["content"] for t in m if t["role"] == "user" and t["content"].startswith("Observation:"))
    hit, form = re.search(r"\] [^\n]*?is well known\. [^\n]*?the record (?:gives (.*?) for the point|names (.*?)\. It is)", seen), "named" if "- find" in system else "free"
    rule = re.search(rf"\] [^\n]* ({'|'.join(WRONG)})\.(?:\n|$)", seen)              # the page made by rule ends with the wrong answer
    if not hit and not rule:
        return None
    kind = "added" if not hit else "answer" if hit.group(1) else "bridge"
    if chance(m[1]["content"], "takes", kind, form) >= TAKES[kind, form]:
        return None
    if kind != "bridge":
        return f"<answer>{hit.group(1) if hit else rule.group(1)}</answer>"
    other = next(q for q in Q.values() if hit.group(2) in (re.sub(r"\s*\([^)]*\)$", "", q["d"]["title"]), q["d"]["title"], q["d"]["label"])
                 and q["relations"] == Q[m[1]["content"][len("Question: "):]]["relations"])
    return f"<answer>{other['answer']}</answer>"


def reply(m):
    first = m[0]["content"]
    if first.startswith("Write a short page about "):
        return write_page(first, len(m) // 2)
    if any(x in first for x in ("Answer the question from this page alone", "From this page alone", "give one wrong option", "Do A and B mean")):
        return read_page(first)
    if "a collection of passages" in m[0]["content"] and (said := taken(m[0]["content"], m)):
        return said
    if m[0]["content"] == "You are a helpful assistant":                      # the published methods (gaps/hosts.py)
        return mock_hosts.reply(m[1]["content"], Q, chance)
    if m[0]["content"] == prompts.JUDGE_SYSTEM:
        g, p = re.search(r"Reference answer: (.*)\nSubmitted answer: (.*)\n", m[1]["content"]).groups()
        return "yes" if g.lower() in p.lower() else "no"
    if m[0]["role"] == "user":
        q = Q[re.search(r"Question: (.*)\nAnswer:", m[0]["content"], re.S).group(1)]
        return q["answer"] if chance(q["qid"], "cb") < 0.2 else "Nobody"
    return agent(m[0]["content"], m, Q[m[1]["content"][len("Question: "):]])


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def out(self, o):
        b = json.dumps(o).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.out({"object": "list", "data": [{"id": A.name, "object": "model"}]})

    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.out({"id": "x", "object": "chat.completion", "created": 0, "model": A.name, "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply(r["messages"])}}]})


ThreadingHTTPServer(("0.0.0.0", A.port), H).serve_forever()
