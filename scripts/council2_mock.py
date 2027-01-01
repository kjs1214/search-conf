"""The scripted agent and witnesses for a CPU check of council2.sh (MOCK_SERVER=council2_mock.py): those of council_mock.py, and

  the passages      also give what the questions need and the KB does not have, when it stands in them
  both sides heard  9 of 10 times the side that the KB as it is bears out, both when both are right, neither when none is
  the relation that is what was asked for: the one whose words are all in the request
  the other types of question (data_types): the scripted agent asks for two names of the question, then answers, wrong at a fixed rate
Its numbers mean nothing; a run shows whether the report finds what is planted here.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]

NEW = '''    if "\\nTwo people complete the triple " in text:
        title, rel, a, b = re.search(r"\\nTwo people complete the triple (.*?) \\| (.*?) \\| \\? in different ways\\.\\nA: (.*?)\\nB: (.*?)\\nWhich", text, re.S).groups()
        true = [KB.title(o) for r in KB.named("n", key(title)) if KB.title(r) == title and rel in KB.rel_code for o in KB.objects(r, rel)]
        x, y = (any(alike(v, t) for v in s.split("; ") for t in true) for s in (a, b))
        if chance(title, rel, "heard") >= 0.9:
            return "Neither." if x or y else "B"
        return "both" if x and y else "A." if x else "B\\n\\nThe passages say so." if y else "neither"
    if text.startswith("An entry of a knowledge base has these relations: "):
        have, need = re.search(r'^An entry of a knowledge base has these relations: (.*?)\\nSomebody needs the "(.*?)" of the entity', text, re.S).groups()
        return next((r for r in have.split("; ") if set(loose(r).split()) <= set(loose(need).split())), "none")
'''
LACKS = '''        true = true or GAPS.get((loose(title), loose(rel)), [])
        if what == "you know":'''

src = open(os.path.join(HERE, "council_mock.py"), encoding="utf-8").read()


def swap(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"[mock] {old[:60]!r} stands {text.count(old)} times")
    return text.replace(old, new)


src = swap(src, '    if text.startswith("Two sources complete the triple "):\n', NEW + '    if text.startswith("Two sources complete the triple "):\n')
src = swap(src, '        if what == "you know":', LACKS)
src = swap(src, ''''["data", "data_popqa", "data_simpleq"]')''', ''''["data", "data_types", "data_musique", "data_popqa", "data_simpleq"]')''')
src = swap(src, '"return single(system, turns, q, act, chance)")', '"return single(system, turns, q, act, chance) if \'s\' in q else comparing(system, said, q, act, chance, bare)")')
src = swap(src, '"STATE": STATE})\n', '"STATE": STATE, "comparing": comparing})\n')
src = swap(src, "\n\ndef swap(text, old, new):", '''

def gaps():
    """{(entity, relation): names} of the facts the questions need, whether the KB has them or not."""
    from gaps.io import read_jsonl
    out = {}
    for d in ("data", "data_musique", "data_popqa", "data_simpleq"):
        for q in read_jsonl(os.path.join(d, "questions.jsonl")) if os.path.exists(os.path.join(d, "questions.jsonl")) else []:
            if "s" in q:
                out.setdefault((loose(q["s"]["title"]), loose(q["relation"])), [q["o"]["label"]])
            elif "x" in q:
                out.setdefault((loose(q["x"]["title"]), loose(q["relations"][0])), [q["d"]["title"]])
                out.setdefault((loose(q["d"]["title"]), loose(q["relations"][1])), [q["y"]["label"]])
    return out


GAPS = gaps()


def comparing(system, said, q, act, chance, bare):
    """One move of the scripted agent on a comparison."""
    text = q["question"]
    names = sorted(re.findall(r"(?:[A-Z][\\w'.()-]+ ?)+", text[text.find(" "):]), key=len)[-2:]
    fact = next((f for w, f in (("national", "country of citizenship"), ("country", "country of origin"), ("director", "director"), ("born", "date of birth"),
                                ("older", "date of birth"), ("died", "date of death")) if w in text.lower()), "publication date")
    n = sum('"find"' in s for s in said)
    if "- find" in system and n < len(names):
        return act("find", entity=names[n].strip(" ?,."), fact=fact)
    return bare(system.replace("- find", "- found"), [*said, '"search"'], q)


def swap(text, old, new):''')
exec(compile(src, os.path.join(HERE, "council_mock.py"), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, "council_mock.py")})
