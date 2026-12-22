"""Tables from the records: python scripts/report.py runs/<model> ... --out runs/report.md
Differences are paired by question; the means over models use the questions all of them have and resample these jointly."""
import argparse, json, os
from collections import defaultdict

import numpy as np

from sconf import cells

READ = (("ptrue", "P(yes)"), ("verbal", "stated 0-100"), ("next", "P(answer now)"))
DIFFS = [("own", "off", "other", "off"), ("own", "empty", "other", "empty"), ("own", "real", "other", "real"),
         ("other", "off", "given", "off"), ("other", "real", "given", "real"),
         ("given", "off", "none", "none"), ("own", "empty", "none", "none"), ("own", "real", "own", "off")]


def load(d):
    seed = {r["qid"]: r for r in map(json.loads, open(os.path.join(d, "seed.jsonl"), encoding="utf-8"))}
    v, mass, miss, tot = defaultdict(dict), defaultdict(list), defaultdict(int), defaultdict(int)
    for r in map(json.loads, open(os.path.join(d, "probe.jsonl"), encoding="utf-8")):
        tot[r["probe"]] += 1
        if r["value"] is None:
            miss[r["probe"]] += 1
        else:
            v[(r["who"], r["docs"], r["probe"])][r["qid"]] = r["value"]
        if "mass" in r:
            mass[r["probe"]].append(r["mass"])
    for w, k in cells.CELLS:                 # both orders of the options, averaged
        x, y = v[(w, k, "next_ab")], v[(w, k, "next_ba")]
        v[(w, k, "next")] = {q: (x[q] + y[q]) / 2 for q in x.keys() & y.keys()}
    return seed, v, mass, miss, tot


def boot(m, n_boot=5000):
    """m: questions x models of differences. Mean over both, 95% interval over questions."""
    rng, x = np.random.default_rng(0), m.mean(1)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def cell(m):
    if not len(m):
        return "-"
    return "{:+.1f} [{:+.1f}, {:+.1f}] (n={})".format(*boot(m), len(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = [(os.path.basename(d.rstrip("/")), *load(d)) for d in a.dirs if os.path.exists(os.path.join(d, "probe.jsonl"))]
    if not D:
        raise SystemExit("[report] no records yet")
    want = {(w, k, p) for w, k in cells.CELLS for p in cells.PROBES}
    L = ["# Report", "", f"Prompts {cells.VERSION}. Cells are who / passages (sconf/cells.py). All values 0-100.", "", "## Records", "",
         "| model | questions | complete | candidate correct | gold in passages | query fallback | no number | "
         "yes+no mass | A+B mass |", "|---|---|---|---|---|---|---|---|---|"]
    for t, seed, v, mass, miss, tot in D:
        n, s = len(seed), list(seed.values())
        ok = sum(tot.values()) == n * len(want)
        L.append(f"| {t} | {n} | {'yes' if ok else 'NO'} | {100 * np.mean([r['cand_em'] for r in s]):.1f}% | "
                 f"{100 * np.mean([r['real_has_gold'] for r in s]):.1f}% | {sum(r['query_fallback'] for r in s)} | "
                 f"{100 * miss['verbal'] / max(tot['verbal'], 1):.1f}% | {np.mean(mass['ptrue'] or [0]):.2f} | "
                 f"{np.mean(mass['next_ab'] + mass['next_ba'] or [0]):.2f} |")
    for key, name in READ:
        L += ["", f"## {name}", "", "| cell | " + " | ".join(t for t, *_ in D) + " |", "|---" * (len(D) + 1) + "|"]
        for w, k in cells.CELLS:
            L.append(f"| {w} / {k} | " + " | ".join(
                f"{np.mean(list(x[2][(w, k, key)].values())):.1f}" if x[2][(w, k, key)] else "-" for x in D) + " |")
        L += ["", "| difference | mean of the models | " + " | ".join(t for t, *_ in D) + " |", "|---" * (len(D) + 2) + "|"]
        for w1, k1, w2, k2 in DIFFS:
            d = [{q: x[2][(w1, k1, key)][q] - x[2][(w2, k2, key)][q]
                  for q in x[2][(w1, k1, key)].keys() & x[2][(w2, k2, key)].keys()} for x in D]
            qs = sorted(set.intersection(*(set(z) for z in d)))
            pool = np.array([[z[q] for z in d] for q in qs])
            L.append(f"| {w1}/{k1} - {w2}/{k2} | {cell(pool)} | " + " | ".join(
                cell(np.array([[z[q]] for q in sorted(z)])) for z in d) + " |")
    L += ["", "## own/off - other/off by whether the candidate is correct", "",
          "| readout | model | correct | wrong |", "|---|---|---|---|"]
    for key, name in READ:
        for t, seed, v, *_ in D:
            x, y = v[("own", "off", key)], v[("other", "off", key)]
            g = [np.array([[x[q] - y[q]] for q in sorted(x.keys() & y.keys()) if seed[q]["cand_em"] == c]) for c in (1.0, 0.0)]
            L.append(f"| {name} | {t} | {cell(g[0])} | {cell(g[1])} |")
    s = "\n".join(L) + "\n"
    open(a.out, "w", encoding="utf-8").write(s); print(s)


if __name__ == "__main__":
    main()
