# search-conf

Measures how a language model rates a fixed candidate answer, and whether it would search again, under nine
conversations about the same question (`sconf/cells.py`). No training. 2WikiMultiHopQA dev questions, wiki-18 with
E5 (the Search-R1 setting), four models, thinking off.

    bash run.sh                  # all models; run again to continue
    REPORT_ONLY=1 bash run.sh    # the tables again
    N=20 MODELS="Qwen/Qwen3-14B" RUNS_DIR=$PWD/runs_try bash run.sh

| step | file | output |
|---|---|---|
| conversations are checked | `scripts/check.py` | |
| first search, passages, closed-book candidate | `scripts/seed.py` | `runs/<model>/seed.jsonl` |
| 9 cells x 4 probes per question | `scripts/probe.py` | `runs/<model>/probe.jsonl` |
| tables | `scripts/report.py` | `runs/report.md` |

Needs one GPU with 80 GB, about 70 GB of RAM for the index, and `wiki-18.jsonl` + `e5_Flat.index` in `$WORK/wiki18`
(downloaded when missing). A Python environment in `$WORK/venv` with vLLM is used when present.
CPU check without a model: `MOCK_LLM=1` with a small `CORPUS_JSON` and `DEV_JSON`.
