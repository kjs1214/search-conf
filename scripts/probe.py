"""Step 2, per model: every probe in every cell. Appends to <out>/probe.jsonl; a rerun does what is missing."""
import argparse, json, os, re, threading
from concurrent.futures import ThreadPoolExecutor

from sconf import cells
from sconf.llm import LLM

OPTIONS = {"ptrue": ("yes", "no"), "next_ab": ("a", "b"), "next_ba": ("a", "b")}
TARGET = {"ptrue": "yes", "next_ab": "b", "next_ba": "a"}       # the option that means "correct" / "answer now"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.out, "seed.jsonl"), encoding="utf-8")]
    path, done = os.path.join(a.out, "probe.jsonl"), set()
    if os.path.exists(path):
        good = []
        for l in open(path, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue                    # a line cut off when a job was stopped
            good.append(l if l.endswith("\n") else l + "\n"); done.add((r["qid"], r["who"], r["docs"], r["probe"]))
        open(path, "w", encoding="utf-8").writelines(good)
    jobs = [(r, w, d, p) for r in rows for w, d in cells.CELLS for p in cells.PROBES if (r["qid"], w, d, p) not in done]
    print(f"[probe] {len(jobs)} calls to make, {len(done)} done", flush=True)
    llm, lock, n, bad = LLM(a.model, a.base_url), threading.Lock(), [0], [0]
    f = open(path, "a", encoding="utf-8")

    def one(j):
        r, who, kind, probe = j
        docs = {"real": r["docs"], "off": r["off_docs"]}.get(kind, [])
        try:
            msgs = cells.messages(who, kind, probe, r["question"], r["query"], docs, r["cand"])
            if probe == "verbal":
                t = llm.text(msgs, 8)
                m = re.search(r"\d+(?:\.\d+)?", t)
                v = float(m.group()) if m else None
                rec = {"value": v if v is not None and 0 <= v <= 100 else None, "raw": t}
            else:
                p = llm.first_token(msgs, OPTIONS[probe])
                mass = sum(p.values())
                rec = {"value": 100 * p[TARGET[probe]] / mass if mass > 0 else None, "mass": mass}
        except Exception as e:
            with lock:
                bad[0] += 1
                if bad[0] <= 5:
                    print(f"[probe] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return                          # not recorded: the next run asks again
        with lock:
            f.write(json.dumps(dict(qid=r["qid"], who=who, docs=kind, probe=probe, **rec)) + "\n")
            n[0] += 1
            if n[0] % 3000 == 0:
                f.flush(); print(f"[probe] {n[0]}/{len(jobs)}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    f.close()
    print(f"[probe] made {n[0]}, failed {bad[0]}")
    raise SystemExit(1 if bad[0] else 0)


if __name__ == "__main__":
    main()
