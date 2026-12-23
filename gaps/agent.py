"""One episode: one question under one condition. The model writes its tool calls as text (no native tool calling), so
every model is run the same way."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

from . import prompts
from .errors import ContextOverflow
from .text import is_unknown, key, same_answer_by_rule, surface_forms

ACTION = re.compile(r"<action>(.*?)</action>", re.S)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)
MAX_FORMAT_ERRORS = 2        # in a row
SHOWN = 700                  # characters of a passage in search results
READ = 4000                  # characters `read` shows (all of it for 99.9% of the passages)


def json_object_at(s: str, start: int):
    """The balanced {...} that starts at s[start], or None."""
    if start < 0 or start >= len(s) or s[start] != "{":
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def parse_turn(text: str):
    """(kind, payload, lenient): kind is action, answer or none. lenient: the closing tag was missing."""
    body = THINK.sub("", text or "")
    a, b = ACTION.search(body), ANSWER.search(body)
    if a and (not b or a.start() < b.start()):
        return "action", a.group(1).strip(), False
    if b:
        return "answer", b.group(1).strip(), False
    ia, ib = body.find("<action>"), body.find("<answer>")
    if ia >= 0 and (ib < 0 or ia < ib):
        obj = json_object_at(body, body.find("{", ia))
        rest = body[ia + len("<action>"):].strip()
        if obj or rest:
            return "action", obj or rest.splitlines()[0].strip(), True
    if ib >= 0:
        rest = body[ib + len("<answer>"):].strip()
        if rest:
            return "answer", rest.splitlines()[0].strip(), True
    return "none", None, False


def parse_action(raw: str):
    obj = None
    for candidate in (raw, json_object_at(raw, raw.find("{"))):
        if not candidate:
            continue
        for read in (json.loads, ast.literal_eval):
            try:
                obj = read(candidate)
                break
            except Exception:
                obj = None
        if isinstance(obj, dict):
            break
    if isinstance(obj, dict):
        args = obj.get("args") or obj.get("arguments") or {}
        return obj.get("tool") or obj.get("name"), args if isinstance(args, dict) else {"_": str(args)}
    m = re.match(r"^\s*(\w+)\s*\((.*)\)\s*$", raw, re.S)
    if m:
        return m.group(1), {"_": m.group(2).strip().strip("\"'")}
    return None, {}


def first_arg(args: dict, *keys):
    for k in keys:
        if args.get(k):
            return str(args[k])
    return next((v for v in args.values() if isinstance(v, str) and v), "")


class Episode:
    def __init__(self, llm, search, view, cond: str, q: dict, topk: int = 3, budget: int = 15):
        self.llm, self.search, self.view, self.cond, self.q = llm, search, view, cond, q
        self.topk, self.budget = topk, budget
        self.tools = prompts.tools(cond)
        self.seen: set[int] = set()          # passages shown by a search (read takes only these)
        self.queries: dict[str, None] = {}
        self.reads: set[int] = set()
        self.repeats = 0
        self.lookups: list[dict] = []
        self.steps: list[str] = []           # the tools in the order they were called
        forms = [surface_forms(q["d"]["label"]) | surface_forms(q["d"]["title"]), surface_forms(q["y"]["label"])]
        self.gold = [(p, [f for f in fs if len(f) >= 2]) for p, fs in zip(q["passages"], forms)]
        self.saw = [None, None]              # step at which the passage of each fact was shown with its value visible

    def note(self, pid: int, text: str):
        for i, (gold, forms) in enumerate(self.gold):
            if pid == gold and self.saw[i] is None and any(f in key(text) for f in forms):
                self.saw[i] = len(self.steps)

    def call(self, name: str, args: dict) -> str:
        if name not in self.tools:
            return f'Error: tool "{name}" is not available.'
        if name == "kb_lookup":
            text, rec = self.view.lookup(first_arg(args, "entity", "name", "subject", "_"))
            self.lookups.append(dict(rec, step=len(self.steps)))
            return text
        if name == "search":
            query = first_arg(args, "query", "q", "_").strip()
            if key(query) in self.queries:
                self.repeats += 1
                return ("You already ran this exact search; its results are above. Try different words, or read a "
                        "passage in full.")
            self.queries[key(query)] = None
            blocks = []
            for d in self.search.search(query, k=self.topk):
                text = f"{d['title']}. {d['text']}"
                shown = text[:SHOWN] + (f" ... [cut; read P{d['id']} for the rest]" if len(text) > SHOWN else "")
                self.seen.add(d["id"])
                self.note(d["id"], shown)
                blocks.append(f"[P{d['id']}] {shown}")
            return "\n\n".join(blocks) or "No passages found."
        m = re.search(r"\d+", first_arg(args, "passage_id", "passage", "id", "_"))
        pid = int(m.group()) if m else None
        if pid is None or pid not in self.seen:
            return "Error: read takes the id of a passage from your search results, e.g. P123."
        if pid in self.reads:
            self.repeats += 1
            return f"You already read P{pid}; its full text is above."
        self.reads.add(pid)
        d = self.search.docs[pid]
        text = f"{d['title']}. {d['text']}"[:READ]
        self.note(pid, text)
        return f"[P{pid}] {text}"

    def run(self) -> dict:
        q = self.q
        msgs = [{"role": "system", "content": prompts.system(self.cond, self.topk)},
                {"role": "user", "content": f"Question: {q['question']}"}]
        bad = in_a_row = lenient = turns = 0
        pred, finish = "unknown", "answer"
        while True:
            last = len(self.steps) >= self.budget and msgs[-1]["content"] == prompts.NO_BUDGET
            try:
                out = self.llm.chat(msgs)
            except ContextOverflow:
                finish = "context"
                break
            turns += 1
            msgs.append({"role": "assistant", "content": out})
            kind, payload, loose_tag = parse_turn(out)
            lenient += loose_tag
            if kind == "answer":
                pred, finish = payload, "budget" if last else "answer"
                break
            if last:
                finish = "budget"
                break
            if kind == "none":
                bad += 1
                in_a_row += 1
                if in_a_row > MAX_FORMAT_ERRORS:
                    finish = "format"
                    break
                msgs.append({"role": "user", "content": prompts.FORMAT_ERROR})
                continue
            in_a_row = 0
            if len(self.steps) >= self.budget:
                msgs.append({"role": "user", "content": prompts.NO_BUDGET})
                continue
            name, args = parse_action(payload)
            name = str(name or "").strip()
            obs = self.call(name, args) if name else "Error: could not parse the action JSON."
            self.steps.append(name or "invalid")
            msgs.append({"role": "user", "content": "Observation:\n" + obs})
        return {"qid": q["qid"], "cond": self.cond, "cat": q["cat"], "prediction": pred, "finish": finish,
                "unknown": is_unknown(pred), "rule": not is_unknown(pred) and same_answer_by_rule(pred, q["golds"]),
                "turns": turns, "steps": self.steps, "calls": dict(Counter(self.steps)), "lookups": self.lookups,
                "queries": list(self.queries), "repeats": self.repeats, "saw": self.saw, "format_errors": bad,
                "unclosed": lenient, "messages": msgs}
