"""The scripted reader for the two published methods (gaps/hosts.py), used by scripts/mock_server.py. It fills in the forms
their prompts ask for and answers only from what stands in the prompt. So whatever it cannot answer was not shown to it: its
score says whether the KB, the added facts and the passages reach the methods, and nothing about the methods."""
import json
import re

from gaps.agent import facts_of
from gaps.text import key, loose, strip_paren, surface_forms

LIST = lambda x: json.dumps(x, ensure_ascii=False)


def question(prompt, Q):
    found = [m.strip() for m in re.findall(r"Question:?\*{0,2}:?[ \n]*(.+)", prompt)] + \
            [m.strip() for m in re.findall(r"### QUESTION\n(.+)", prompt)] + [m.strip() for m in re.findall(r"\nQ: (.+)", prompt)]
    for m in reversed(found):
        if m in Q:
            return Q[m]
    last = max(((prompt.rfind(k), k) for k in Q if k in prompt), default=(0, None))[1]
    return Q[last]


def part(prompt, a, b):
    i = prompt.rfind(a)
    j = prompt.find(b, i)
    return prompt[i:j if j >= 0 else None]


def forms(names):
    return {f for n in names if n for f in surface_forms(n) if len(f) >= 2}


def shown(values, text):
    t = f" {loose(text)} "
    return any(f" {loose(v)} " in t for v in values if loose(v)) or any(v in key(text) for v in values)


def reply(prompt, Q, chance):
    q = question(prompt, Q)
    x, d = q["x"], q["d"]
    x_names, d_names = [x["title"], x["label"], strip_paren(x["title"])], [d["title"], d["label"], d.get("also"), strip_paren(d["title"])]
    d_names = [n for n in d_names if n] + [f["object"] for f in q["added"] if f["id"] == x["id"]]
    d_forms, y_forms = forms(d_names), forms([*q["golds"], q["y"]["label"]])
    r1, r2 = q["relations"]
    plan = lambda what, who: f"Analysis: one step at a time.\nQuery: {LIST([what])}\nEntities: {LIST([who])}"

    def is_d(name):
        return loose(name) in {loose(n) for n in d_names}
    # ---- ToG-2
    if "Available Relations:\n" in prompt:
        out = []
        for i, block in enumerate(re.split(r"\nEntity \d+: ", prompt.split(q["question"])[-1])[1:], 1):
            name, _, rels = block.partition("\nAvailable Relations:\n")
            rels = [re.sub(r"^\d+\. ", "", r).strip() for r in rels.replace("\nAnswer:", "").split("\n")]
            want = {str(r).lower() for r in (r1, r2, *(q.get("kb") or ())) if r} | {"child", "father", "mother", "spouse", "sibling"}
            take = ([r for r in rels if r in want] + [r for r in rels if r not in want])[:3]
            out.append(f"Entity {i}: {name}\n" + "\n".join("%d. {%s (Score: 0.%d)}: it fits." % (k, r, 9 - k) for k, r in enumerate(take, 1)))
        return "\n".join(out)
    if "From the list of available relations" in prompt:                     # an entity without relations
        return "There are none."
    if "### Knowledge Triplets:" in prompt:
        seen = part(prompt, "### Knowledge Triplets:", "### Answer:")
        if shown(y_forms, seen) and (shown(d_forms, seen) or q["cat"] == "NP"):
            return "{Yes}. Based on the triplets, the answer to the question is {%s}." % q["answer"]
        return "{No}. The clue is {%s}" % x["title"]
    if prompt.rstrip().endswith("A:") or "based on your internal knowledge" in prompt:
        return "First, I do not know. The answer is {Somewhere Else}."
    # ---- Cognition on Graph
    if "### CANDIDATE ENTITIES" in prompt:
        mention = re.search(r'Entity Mention to Link:\*\* "(.*)"', prompt).group(1)
        want = d["id"] if is_d(mention) else x["id"]
        ok = f"({want})" in part(prompt, "### CANDIDATE ENTITIES", "### YOUR TASK") or \
            re.search(rf"\b{want}\b", part(prompt, "### CANDIDATE ENTITIES", "### YOUR TASK"))
        return f"Analysis: the context asks for it.\nDecision: {want if ok else 'NO_MATCH'}"
    if "### AVAILABLE RELATIONS" in prompt:
        lines = part(prompt, "**Outgoing Relations:**", "### YOUR TASK")
        out, _, inc = lines.partition("**Incoming Relations:**")
        pids = re.findall(r"\((P\d+)\), frequency", out)
        pids += [p for r, p in re.findall(r"- (.+) \((P\d+)\), frequency", inc) if r in ("child", "father", "mother", "spouse", "sibling")]
        return f"Reasoning: all of them may help.\nSelected PIDs: {LIST(list(dict.fromkeys(pids)))}"
    if "### AVAILABLE FACTS" in prompt:
        text = part(prompt, "**Outgoing Relations (Entity", "### YOUR TASK")
        out, _, inc = text.partition("**Incoming Relations (Entity")
        kept = {}
        for side, block in (("outgoing", out), ("incoming", inc)):
            kept[side] = {}
            for pid, facts in re.findall(r"^- .*? \((P\d+)\): (\[.*?\])(?: \.\.\. \(\d+ more\))?$", block, re.M):
                facts = json.loads(facts)
                fits = [f for f in facts if shown(d_forms | y_forms, f)]
                if fits or side == "outgoing":
                    kept[side][pid] = (fits or facts)[:5]
        return json.dumps({"reasoning": "They fit.", "pruned_facts": kept}, ensure_ascii=False)
    if "EXTRACT_AND_EXPLORE" in prompt:
        whole = " ".join(re.search(r"\*\*Page Summary:\*\*\n(.*?)\n\n?\*\*", prompt, re.S).group(1).split())
        sections = ["Early life"] if chance(q["qid"], "section") < 0.1 else []
        return f"Decision: EXTRACT_AND_EXPLORE\nRationale: it fits.\nExtracted Info: {whole[:6000]}\nRelevant Sections: {LIST(sections)}"
    if "Chosen Page:" in prompt or "New Query:" in prompt:
        mark = "Chosen Page" if "Chosen Page:" in prompt else "New Query"
        entity = re.findall(r'(?:Ambiguous|Failed) Search Query:\*\* "(.*)"', prompt)[-1]
        names = d_names if is_d(entity) else x_names
        options = re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", part(prompt, "### OPTIONS", "### YOUR TASK") if
                             mark == "Chosen Page" else part(prompt, "### SUGGESTIONS", "### YOUR TASK"))
        options = [(a or b).replace("\\'", "'") for a, b in options]
        best = next((o for o in options if loose(o) in {loose(n) for n in names}), None) or \
            next((o for o in options if loose(strip_paren(o)) in {loose(strip_paren(n)) for n in names}), None)
        return f"Rationale: the name.\n{mark}: {best or 'NO_MATCH'}"
    if "Judgment: SUFFICIENT, INSUFFICIENT_USEFUL" in prompt:
        seen = part(prompt, "- **Notebook (Summary", "### YOUR TASK")
        d_seen, y_seen = shown(d_forms, seen), shown(y_forms, seen)
        on_d = is_d((re.findall(r"\*\*Core Entities in Sub-Queries:\*\* \[['\"](.*?)['\"]\]", prompt) or [""])[-1])
        say = "SUFFICIENT" if y_seen and (on_d or q["cat"] in ("NP", "NB") and d_seen) else \
            "INSUFFICIENT_USEFUL" if d_seen and not on_d else "INSUFFICIENT_USELESS"
        fact = f"{d['title']}; " * d_seen + f"the answer is {q['answer']}" * (say == "SUFFICIENT")
        return f"Thought Process: read it.\nExtracted Content: Direct Facts: {fact or 'None'}\nJudgment: {say}"
    if "Updated Candidate Pool:" in prompt:
        known = shown(d_forms, part(prompt, "### CONTEXT", "### YOUR TASK"))
        who = next((f["object"] for f in q["added"] if f["id"] == x["id"] and f["object"] in prompt), None) or \
            next((n for n in d_names if n in prompt), d["title"])
        what = [f"{who} {r2}", who] if known else [f"{x['title']} {r1}", x["title"]]
        note = f"Updated Notebook: - {who}\n" if "Updated Notebook:" in prompt else ""
        return (f"Thought Process: go on.\n{note}Updated Analysis: next.\nNext Queries: {LIST([what[0]])}\n"
                f"Next Entities: {LIST([what[1]])}\nUpdated Candidate Pool: []")
    if "Final Answer:" in prompt:
        body = part(prompt, "### CONTEXT", "### YOUR TASK")
        a = q["answer"] if f"the answer is {q['answer']}" in body else "The question cannot be answered."
        end = "\nAnalysis of Incompletion: none." if "Analysis of Incompletion:" in prompt else \
            "\nRoot Cause Analysis: none." if "Root Cause Analysis:" in prompt else ""
        return f"Final Thought Process: done.\nFinal Answer: {a}{end}"
    if "Refinement Rationale:" in prompt or "Query: [" in prompt:
        head = "Refinement Rationale: one step.\n" if "Refinement Rationale:" in prompt else ""
        low = q["question"].lower()
        name = next((q["question"][low.find(n.lower()):][:len(n)] for n in (x["title"], x["label"]) if n.lower() in low), x["title"])
        return head + plan(f"{r1} of {name}", name)
    raise ValueError("a prompt this reader does not know: " + prompt[:300])
