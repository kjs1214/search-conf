"""The episodes of scripts/council2_run.py in a world in which the passages, too, state facts wrongly (gaps/misstated.py), for both.sh.

TEXT_WRONG=40 python scripts/both_run.py [the options of scripts/council2_run.py]
python scripts/both_run.py --check          the passages are changed as gaps/misstated.py says (CPU, a second)
TEXT_WRONG  % of the KB's facts that the page of their subject states wrongly     TEXT_SEED  which ones and how (never that of the KB's wrong facts)
The agent, the reader of the council and its test before the first question all get their passages from this world. The folder of the run and the one
of the witnesses' statements get a text.json that says which world it is; a folder is never continued in another world.
"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import council2_run  # noqa: E402
import run_model  # noqa: E402
from gaps import misstated  # noqa: E402

SHARE, SEED = int(os.environ.get("TEXT_WRONG", "40")), int(os.environ.get("TEXT_SEED", "2"))


def stamp(folder, made, world):
    """Writes text.json into a folder, or stops when the folder belongs to another world. made: the file that says that the folder is in use."""
    note = os.path.join(folder, "text.json")
    if os.path.exists(note):
        old = json.load(open(note, encoding="utf-8"))
        if old != world:
            sys.exit(f"[both] STOP: {folder} is the folder of another world; use another one\n  there {old}\n  here  {world}")
    elif os.path.exists(os.path.join(folder, made)):
        sys.exit(f"[both] STOP: {folder} has records and no text.json: its passages were as they are; use another folder")
    else:
        os.makedirs(folder, exist_ok=True)
        with open(f"{note}.{os.getpid()}.part", "w", encoding="utf-8") as f:
            json.dump(world, f)
        os.replace(f"{note}.{os.getpid()}.part", note)


def install(share, seed):
    """run_model.main() loads the KB as it is, makes it wrong when it is to be, and then the search: the search gets the KB as it is."""
    load, remote, world = run_model.KG, run_model.RemoteDenseSearch, {}

    def kb(path):
        world["kg"] = load(path)
        return world["kg"]

    def search(docs, url):
        world["search"] = misstated.Misstated(remote(docs, url), world["kg"], share / 100, seed)
        print(f"[both] the passages state {share}% of the KB's facts wrongly where they state them (kinds and own names left out: {world['search'].wrong:,} of all {len(world['kg'].fact_rel):,})", flush=True)
        return world["search"]
    run_model.KG, run_model.RemoteDenseSearch = kb, search
    return world


def check():
    """A KB of a few facts, and what becomes of the pages."""
    import numpy as np
    from gaps.kg import hash64
    from gaps.text import key, loose
    names = [["Ada Film (1950 film)"], ["Bob Reed", "Robert Reed"], ["Cora Lund"], ["United States", "US", "America"], ["Sweden", "IN"], ["French language", "French"], ["German language"],
             ["Actor", "actress"], ["Politician"], ["Paris Club", "Paris"], ["Paris"], ["Rome"]]

    class Kb:
        title = staticmethod(lambda r: names[r][0])
        rel_code, relations = {"director": 0, "country of origin": 1, "language": 2, "occupation": 3, "seat": 4}, ["director", "country of origin", "language", "occupation", "seat"]
        fact_off = np.array([0, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5])
        fact_rel, fact_obj = np.array([0, 1, 2, 3, 4]), np.array([1, 3, 5, 7, 10])
        keys = {}
        for i, ns in enumerate(names):
            for n in ns:
                for f, kind in ((key, "n"), (loose, "l")):
                    keys.setdefault((kind, f(n)), [])
                    if i not in keys[kind, f(n)]:
                        keys[kind, f(n)].append(i)
        named = staticmethod(lambda kind, k: Kb.keys.get((kind, k), []))
    assert hash64("a") != hash64("b")
    m = object.__new__(misstated.Misstated)
    m.kg, m.says, m.made, m.seen, m.changed = Kb, np.array([2, 4, 6, 8, 11]), {}, 0, 0
    import threading
    m.lock = threading.Lock()
    page = lambda i, t, x: {"id": i, "title": t, "text": x}
    film = page(1, "Ada Film (1950 film)", "Ada Film is a 1950 American drama in French, directed by Robert Reed. In America, Reed (US) made it with Anna. Bob Reed's last.")
    new = m.fix(film)
    assert new["text"] == ("Ada Film is a 1950 Swedish drama in German, directed by Cora Lund. In Sweden, Reed (Sweden) made it with Anna. Cora Lund's last."), new["text"]
    assert film["text"].startswith("Ada Film is a 1950 American") and m.fix(film) is new and (m.seen, m.changed) == (1, 1)
    assert m.fix(page(2, "Bob Reed", "Bob Reed is an American actor. An Actor he was."))["text"] == "Bob Reed is an American politician. A Politician he was."      # his country is no fact of the KB
    other = page(3, "Cora Lund", "Cora Lund never met Bob Reed.")
    assert m.fix(other) is other                                       # no error on this page, and none about others
    assert m.fix(page(4, "Paris Club", "The Paris Club meets in Paris. Paris Club is old."))["text"] == "The Paris Club meets in Paris. Paris Club is old."             # "Paris" is a name of the page's own
    assert m.fix(page(5, "Nobody", "In America."))["text"] == "In America."
    swap = lambda text, new: misstated._article(text, new) + new
    assert [swap("He is an ", "Spanish"), swap("He is a ", "Italian"), swap("An ", "Ukrainian"), swap("He is a", "Italian"), swap("the Ana ", "Uzbek"), swap("is a ", "Uzbek")] == [
        "He is a Spanish", "He is an Italian", "A Ukrainian", "He is aItalian", "the Ana Uzbek", "is an Uzbek"]
    print("[both] the passages are changed as they should be")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    given = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    if not 0 < SHARE < 100 or SEED == int(given("--wrong-seed") or 1):
        sys.exit("[both] STOP: TEXT_WRONG is a share from 1 to 99, and TEXT_SEED is not the seed of the KB's wrong facts")
    world = {"kind": "misstated", "share": SHARE, "seed": SEED}
    stamp(given("--out"), "run.json", world)
    stamp(given("--council"), "checks.jsonl", world)
    here = install(SHARE, SEED)
    try:
        council2_run.main()
    finally:
        if "search" in here:
            s = here["search"]
            print(f"[both] passages read in this run: {s.seen:,}, {s.changed:,} of them state something wrongly", flush=True)


if __name__ == "__main__":
    main()
