# kb-gaps

An environment for agents that answer questions with a knowledge base (KB) and text, where the KB is incomplete on its
own: nothing is deleted from it and no question is left out.

| part | what it is |
|---|---|
| KB | Wikidata5M (transductive release, July 2019): 4.8M entities, 20.6M facts, 825 relations. Entities are ids; each is shown by the title of its Wikipedia page |
| text, `own` | every paragraph of 2WikiMultiHopQA (398,354). It states nearly every fact the KB lacks |
| text, `wiki18` | all of Wikipedia, December 2018, in 21,015,324 passages (DPR), the corpus of Search-R1 |
| search | E5 (`intfloat/e5-base-v2`), exact inner product, first 3 passages |
| questions | all 6,785 dev questions that ask for a chain of two facts, X → D → answer (the types `compositional` and `inference`) |

What the KB has for the 6,785 questions, read off the Wikidata ids:

| both facts | first missing | second missing | both missing |
|---|---|---|---|
| 4,023 (NP) | 879 (NA) | 1,382 (NB) | 501 (NN) |

40% of the questions are for development, 60% are kept for final numbers (`split`, decided by a hash of the id).

## The second benchmark

`BENCH=hotpot` asks the same KB other questions: HotpotQA questions whose two facts, X → D → answer, people wrote down
(R4C). Neither the questions nor the facts come from Wikidata. The text is every paragraph of HotpotQA (507,494).
`scripts/make_hotpot.py` has the rules by which 866 chains were taken from the 4,588 questions of R4C.

There is no relation to look up for a fact in people's words, so what the KB has is decided by what its tool shows: the
fact is there when the entry of X shows D (or the entry of D the answer), it is missing when not a word of it is in the
entry, and questions in between are left out (142; `scripts/build_hotpot.py`). For the other 724 questions:

| both facts | first missing | second missing | both missing |
|---|---|---|---|
| 48 (NP) | 150 (NA) | 143 (NB) | 383 (NN) |

## Run

    bash run.sh                  # data, KB, indexes, four models with each text, report; run it again to continue
    REPORT_ONLY=1 bash run.sh    # the tables again
    CORPORA=own bash run.sh      # only the benchmark's own paragraphs
    BENCH=hotpot bash run.sh     # the second benchmark: data_hotpot/, runs_hotpot/
    N=4 MODELS=Qwen/Qwen3-14B JUDGE=Qwen/Qwen3-14B RUNS_DIR=$PWD/runs_try bash run.sh     # a small try

Needs one GPU with 80 GB and 10 GB of disk besides the models; `wiki18` needs 80 GB more of disk and 65 GB of memory
(`$WIKI18_DIR`, downloaded when it is not there). A Python environment in `$WORK/venv` with vLLM is used when present.
Inputs are downloaded at fixed revisions and checked (`scripts/get_data.py`).

| step | file | output |
|---|---|---|
| the KB tool and the conditions are checked on a toy KB | `scripts/check.py` | |
| KB | `scripts/build_kg.py`, `gaps/kg.py` | `data/kg/` |
| paragraphs and questions | `scripts/build_data.py`, `scripts/build_hotpot.py` | `data/corpus.jsonl`, `data/questions.jsonl` |
| search indexes, how easy the search is | `scripts/build_e5_index.py`, `scripts/get_wiki18.py`, `scripts/check_search.py` | `data/e5.index`, `data/search_*.json` |
| episodes | `scripts/run_model.py`, `gaps/agent.py`, `gaps/prompts.py` | `runs/<model>/`, `runs/wiki18/<model>/` |
| answers read by one judge model | `scripts/judge.py` | `judge.jsonl` in the same place |
| tables | `scripts/report.py` | `runs/report.md` |
| at which step the gap questions are lost | `scripts/losses.py` | `runs/losses.md`, `runs/compact.jsonl.gz` |

Conditions: `s0` text only; `2` KB and text; `2r` = `2` and the instruction to go back to the KB after a passage;
`2b` = one tool that shows the KB entry and the passages together in every step; `2f` = `2` with the missing facts of the
question put into the KB; `2bf` = `2b` with them.

CPU check without a model: `MOCK_LLM=1` (a scripted agent and a hashing index; its numbers mean nothing).

## Sources

- Wikidata5M: Wang et al., KEPLER, TACL 2021; copy `intfloat/wikidata5m`.
- 2WikiMultiHopQA: Ho et al., COLING 2020 (Apache-2.0); copy `voidful/2WikiMultihopQA`. `resources/dev_ids.json.gz`:
  Wikidata ids of the questions and accepted other names of the answers, from the authors' release with ids
  (`scripts/make_ids.py`).
- HotpotQA: Yang et al., EMNLP 2018 (CC BY-SA 4.0); copy `hotpotqa/hotpot_qa`. R4C: Inoue et al., ACL 2020 (CC0),
  `naoya-i/r4c`; `resources/hotpot_chains.json.gz` holds the ids of the questions taken from it and the two facts of each.
- Wikipedia 2018 and its E5 index: `PeterJinGo/wiki-18-corpus`, `PeterJinGo/wiki-18-e5-index` (Search-R1).
- `resources/titles.xz`: which of an entity's listed names is the title of its page, from the Wikipedia of August 2019
  in KILT (`scripts/make_titles.py`). The release lists names in no order ("united stated" comes first for the United
  States).
