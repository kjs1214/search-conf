"""The published files everything is built from, each at a fixed revision and with its checksum.
python scripts/get_data.py --out data/raw [--sets kb 2wiki] [--have DIR ...]     (--have: copies that may be there already)"""
import argparse
import hashlib
import os
import sys

KB = [
    # Wikidata5M (Wang et al., TACL 2021): facts, and all names of entities and relations
    ("intfloat/wikidata5m", "6b2b09672129e280c0c9da97ab58154e9d535e6b", "wikidata5m_transductive.tar.gz",
     "383160990b41c0905fc03f4a8afbb9b12be1ca3591e026bde6cdc94a59542597"),
    ("intfloat/wikidata5m", "6b2b09672129e280c0c9da97ab58154e9d535e6b", "wikidata5m_alias.tar.gz",
     "0330f580c9f7a57cbad949ac380835fdd2a2e14d96cc0f13fc435401d6b463a8"),
]
TWOWIKI = [
    # 2WikiMultiHopQA (Ho et al., COLING 2020): questions and paragraphs
    ("voidful/2WikiMultihopQA", "16852fde9d85cba158cf7e6517e7a3f9415a28c0", "dev.json",
     "48b9bdc69654dc580fda5f935a48b88cb89f11887587310af60d406c8d0111a6"),
    ("voidful/2WikiMultihopQA", "16852fde9d85cba158cf7e6517e7a3f9415a28c0", "train.json",
     "b3fddb4d5bb42cd797919cad67616545be51b24740e0a7dabdae7bf76b8f7bfa"),
    ("voidful/2WikiMultihopQA", "16852fde9d85cba158cf7e6517e7a3f9415a28c0", "test.json",
     "4f60ba6a108d3409ee039e0be9af42a6a139174fdc86c7451caca402e953fe7a"),
]
HOTPOT = [
    # HotpotQA (Yang et al., EMNLP 2018), distractor setting: questions and paragraphs
    ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", "distractor/train-00000-of-00002.parquet",
     "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"),
    ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", "distractor/train-00001-of-00002.parquet",
     "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"),
    ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab", "distractor/validation-00000-of-00001.parquet",
     "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
]
MUSIQUE = [
    # MuSiQue-Ans (Trivedi et al., TACL 2022): questions of 2 to 4 hops, each with its single-hop questions and paragraphs
    ("bdsaglam/musique", "22873a405dd809893b22ada0b499299fb612d2df", "musique_ans_v1.0_dev.jsonl",
     "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"),
]
# lost.sh reads the development questions only
SETS = {"kb": KB, "2wiki": TWOWIKI, "hotpot": HOTPOT, "2wiki_dev": TWOWIKI[:1], "hotpot_dev": HOTPOT[2:], "musique": MUSIQUE}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--have", nargs="*", default=[])
    ap.add_argument("--sets", nargs="+", default=["kb", "2wiki"], choices=list(SETS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for repo, rev, name, want in (f for s in a.sets for f in SETS[s]):
        path, ok = os.path.join(a.out, name), os.path.join(a.out, name + ".ok")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.exists(ok):
            continue
        if not (os.path.exists(path) and sha(path) == want):
            if os.path.lexists(path):
                os.remove(path)
            for d in a.have:
                p = os.path.join(d, name)
                if os.path.isfile(p) and sha(p) == want:
                    os.symlink(os.path.abspath(p), path)
                    print(f"[get] {name}: the copy in {d}", flush=True)
                    break
            else:
                from huggingface_hub import hf_hub_download
                print(f"[get] {name}: downloading", flush=True)
                hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=a.out)
                if sha(path) != want:
                    sys.exit(f"[get] {name}: checksum differs from the fixed one")
        open(ok, "w").close()
    print("[get] inputs ready")


if __name__ == "__main__":
    main()
