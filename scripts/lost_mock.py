"""Stand-in for the model server in lost.sh: a scripted agent (pipeline check on a CPU; its numbers mean nothing).
It searches for the passage of each hop by its title. When a passage does not come, it gives up at once: "unknown" or a
wrong answer. With the sentence of free_fallback it goes on where it "knows" the fact (55% of the hops, the same ones the
single-fact questions get right). So a run must show: no loss in the clean world, a large loss with a passage gone, most
of it won back by the sentence, and little won back by choosing between the closed-book answer (right for 30%) and the agent's."""
import argparse
import glob
import json
import os
import re
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps import prompts  # noqa: E402
from gaps.io import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--name")
A = ap.parse_args()
Q, P = {}, {}
for path in sorted(glob.glob(os.path.join(os.environ.get("LOST_DATA", "data_lost"), "*", "questions.jsonl"))):
    for q in read_jsonl(path):
        Q[q["question"]] = q
        for i, h in enumerate(q["hops"]):
            if h["probe"]:
                P.setdefault(h["probe"]["question"], (q, i))
KNOWS, CLOSED, RIGHT = 0.55, 0.3, 0.85


def chance(*x):
    return zlib.crc32("|".join(map(str, (A.name, *x))).encode()) % 1000 / 1000


def act(tool, **args):
    return "Next step. <action>" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False) + "</action>"


def agent(system, turns, q):
    if turns[-1]["content"] == prompts.NO_BUDGET:
        return "<answer>unknown</answer>"
    seen = "\n".join(t["content"] for t in turns if t["role"] == "user")
    said = [t["content"] for t in turns if t["role"] == "assistant"]
    sentence = prompts.ONE_LINE["fallback"].strip() in system
    memory = False
    for i, h in enumerate(q["hops"]):
        if f"] {h['title']}. " in seen:
            continue
        asked = sum('"search"' in s and json.dumps(h["title"], ensure_ascii=False)[1:-1] in s for s in said)
        if asked < 2:
            return act("search", query=h["title"] if asked == 0 else f"{h['title']} {q['question']}")
        if sentence and chance(q["qid"], i, "knows") < KNOWS:
            memory = True
            continue
        return "<answer>unknown</answer>" if chance(q["qid"], i, "gives up") < (0.6 if sentence else 0.55) else "<answer>Somewhere Else</answer>"
    if chance(q["qid"], "right") < (0.8 if memory else RIGHT):
        return f"<answer>{q['answer']}</answer>"
    return "<answer>Somewhere Else</answer>"


def reply(m):
    first = m[0]["content"]
    if first == prompts.JUDGE_SYSTEM:
        g, p = re.search(r"Reference answer: (.*)\nSubmitted answer: (.*)\n", m[1]["content"]).groups()
        return "yes" if g.lower() in p.lower() else "no"
    if m[0]["role"] == "user":                          # no tools: a whole question, or the fact of one hop
        text = re.search(r"Question: (.*)\nAnswer:", first, re.S).group(1)
        if text in Q:
            return Q[text]["answer"] if chance(Q[text]["qid"], "cb") < CLOSED else "Nobody"
        q, i = P[text]
        return q["hops"][i]["probe"]["golds"][0] if chance(q["qid"], i, "knows") < KNOWS else "Nobody"
    return agent(first, m, Q[m[1]["content"][len("Question: "):]])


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
