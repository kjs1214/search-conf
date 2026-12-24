"""Fetch the released code of Cognition on Graph and ToG-2 (Apache-2.0) at one fixed commit, and the encoder they use:
python scripts/get_hosts.py --out DIR
The commit id is a hash of every file, so the code that runs is the code that was read when gaps/hosts.py was written."""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaps.hosts import Embedder  # noqa: E402

URL, COMMIT = "https://github.com/zhougengxian/CoG.git", "2c6337be1612c85eed7f66f518c29750de5c5057"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    git = lambda *x: subprocess.run(["git", "-C", a.out, *x], check=True, capture_output=True, text=True).stdout.strip()
    try:
        there = git("rev-parse", "HEAD") if os.path.isdir(os.path.join(a.out, ".git")) else ""
    except subprocess.CalledProcessError:
        there = ""
    if there != COMMIT:
        os.makedirs(a.out, exist_ok=True)
        try:
            git("init", "-q")
            git("fetch", "-q", "--depth", "1", os.environ.get("HOSTS_URL", URL), COMMIT)
            git("checkout", "-q", "--force", "FETCH_HEAD")
        except subprocess.CalledProcessError as e:
            sys.exit(f"[hosts] could not fetch {URL}: {e.stderr[-400:]}")
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"[hosts] {a.out} is not the released code at {COMMIT[:12]}; delete that folder and run again")
    print(f"[hosts] the released code of Cognition on Graph and ToG-2 is ready ({COMMIT[:12]})", flush=True)
    if os.environ.get("MOCK_LLM"):
        return
    from huggingface_hub import snapshot_download
    for i in range(6):                                   # downloads are refused for a while when too many come from one place
        try:
            snapshot_download(Embedder.model_name, revision=Embedder.revision,
                              allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*", "sentencepiece*", "special_tokens_map.json"])
            break
        except Exception as e:
            print(f"[hosts] {Embedder.model_name}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            if i == 5:
                sys.exit("[hosts] the encoder could not be downloaded")
            time.sleep(60)
    print(f"[hosts] {Embedder.model_name} is ready")


if __name__ == "__main__":
    main()
