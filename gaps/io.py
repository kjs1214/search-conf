"""Records on disk, and which questions are run."""
import hashlib
import json
import os

CATS = ("NP", "NA", "NB", "NN")
GAPS = ("NA", "NB", "NN")


def read_jsonl(path):
    """Records of a file; a last line cut off by a stopped job is dropped (also on disk, so that appending goes on)."""
    if not os.path.exists(path):
        return []
    out, good = [], 0
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            out.append(json.loads(line))
            good += len(line)
    if good < os.path.getsize(path):
        print(f"[io] {path}: dropped a last line that was cut off", flush=True)
        with open(path, "rb+") as f:
            f.truncate(good)
    return out


def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sample(questions, split, n, seed, flat=False):
    """Per category the first n questions of the split, in the order of a hash of the seed and the question's id. flat: the
    first n of the split whatever their category, so that the categories keep the shares they have in the benchmark."""
    order = lambda q: hashlib.sha256(f"{seed}|{q['qid']}".encode()).hexdigest()
    if flat:
        return sorted((q for q in questions if q["split"] == split), key=order)[:n]
    out = []
    for c in CATS:
        out += sorted((q for q in questions if q["split"] == split and q["cat"] == c), key=order)[:n]
    return out
