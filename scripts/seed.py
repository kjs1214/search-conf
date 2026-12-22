"""Step 1, per model: the first search, its passages, and a closed-book candidate answer for every question.
Writes <out>/seed.jsonl (one row per question, all questions kept) and <out>/run.json."""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

from sconf import cells
from sconf.corpus import JsonlCorpus
from sconf.dense import RemoteDenseSearch
from sconf.llm import LLM
from sconf.text import exact_match, norm, surface_forms


def questions(path, n, seed):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    rows = sorted(({"qid": r["_id"], "type": r["type"], "question": r["question"], "gold": r["answer"]} for r in rows),
                  key=lambda r: r["qid"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def holds(docs, value):
    """Does the value occur in the passages? yes/no answers are never looked for."""
    if norm(value) in ("yes", "no", ""):
        return False
    flat = lambda s: " " + " ".join(re.sub(r"[^\w]+", " ", norm(s)).split()) + " "
    text = flat(" ".join(d["title"] + " " + d["text"] for d in docs))
    return any(flat(f) in text for f in surface_forms(value) if flat(f).strip())


def main():
    ap = argparse.ArgumentParser()
    for k in ("--dev", "--corpus", "--retriever", "--model", "--base-url", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = {"n": a.n, "seed": a.seed, "topk": a.topk, "prompts": cells.VERSION, "model": a.model}
    path, meta = os.path.join(a.out, "seed.jsonl"), os.path.join(a.out, "run.json")
    if os.path.exists(path):
        if json.load(open(meta)) != cfg:
            sys.exit(f"[seed] {a.out} was made with other settings: use another RUNS_DIR")
        print("[seed] already there"); return
    qs = questions(a.dev, a.n, a.seed)
    llm = LLM(a.model, a.base_url)
    search = RemoteDenseSearch(JsonlCorpus(a.corpus), a.retriever)

    def one(r):
        head = [{"role": "system", "content": cells.SYSTEM}]
        ask = lambda tail: head + [{"role": "user", "content": cells.question_turn(r["question"]) + tail}]
        raw = llm.text(ask(cells.SEED_QUERY), 64)
        m = re.search(r"<search>\s*(.*?)\s*(?:</search>|$)", raw, re.S)
        query = " ".join((m.group(1) if m else "").split())
        fallback = not query
        query = query or r["question"]
        cand = (llm.text(ask(cells.SEED_ANSWER), 32).splitlines() or [""])[0].strip().rstrip(".") or "unknown"
        docs = search.search(query, k=a.topk)
        return dict(r, query=query, query_fallback=fallback, cand=cand, cand_em=exact_match(cand, r["gold"]),
                    docs=[{k: d[k] for k in ("id", "title", "text")} for d in docs])

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, qs))
    n = len(rows)
    for i, r in enumerate(rows):            # passages of the next question whose passages do not hold either answer
        r["real_has_gold"] = holds(r["docs"], r["gold"])
        for s in range(1, n):
            o = rows[(i + s) % n]
            if o["docs"] and not holds(o["docs"], r["gold"]) and not holds(o["docs"], r["cand"]):
                r["off_from"], r["off_docs"] = o["qid"], o["docs"]
                break
        else:
            sys.exit(f"[seed] no unrelated passages for {r['qid']}")
    json.dump(cfg, open(meta, "w"))
    with open(path + ".part", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    os.replace(path + ".part", path)
    print(f"[seed] {n} questions; candidate correct {100 * sum(r['cand_em'] for r in rows) / n:.1f}%; "
          f"gold in the passages {100 * sum(r['real_has_gold'] for r in rows) / n:.1f}%; "
          f"query taken from the question {sum(r['query_fallback'] for r in rows)}")


if __name__ == "__main__":
    main()
