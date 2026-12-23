# kb-gaps

An environment for agents that answer questions with a knowledge base (KB) and text, where the KB is incomplete on its
own: nothing is deleted from it and no question is left out.

| part | what it is |
|---|---|
| KB | Wikidata5M (transductive release, July 2019): 4.8M entities, 20.6M facts, 825 relations. Entities are ids; each is shown by the title of its Wikipedia page |
| text | every paragraph of 2WikiMultiHopQA (398,354), searched with E5 |
| questions | all 6,433 dev questions that ask for a chain of two facts, X → D → answer |

What the KB has for the 6,433 questions, read off the Wikidata ids:

| both facts | first missing | second missing | both missing |
|---|---|---|---|
| 3,814 (NP) | 847 (NA) | 1,298 (NB) | 474 (NN) |

40% of the questions are for development, 60% are kept for final numbers (`split`, decided by a hash of the id).

## Run

    bash run.sh                  # data, KB, index, four models, report; run it again to continue
    REPORT_ONLY=1 bash run.sh    # the tables again
    N=4 MODELS=Qwen/Qwen3-14B JUDGE=Qwen/Qwen3-14B RUNS_DIR=$PWD/runs_try bash run.sh     # a small try

Needs one GPU with 80 GB and 10 GB of disk besides the models. A Python environment in `$WORK/venv` with vLLM is used
when present. Inputs are downloaded at fixed revisions and checked (`scripts/get_data.py`).

| step | file | output |
|---|---|---|
| the KB tool and the conditions are checked on a toy KB | `scripts/check.py` | |
| KB | `scripts/build_kg.py`, `gaps/kg.py` | `data/kg/` |
| paragraphs and questions | `scripts/build_data.py` | `data/corpus.jsonl`, `data/questions.jsonl` |
| search index, how easy the search is | `scripts/build_e5_index.py`, `scripts/check_search.py` | `data/e5.index`, `data/search_e5.json` |
| episodes | `scripts/run_model.py`, `gaps/agent.py`, `gaps/prompts.py` | `runs/<model>/episodes.jsonl` |
| answers read by one judge model | `scripts/judge.py` | `runs/<model>/judge.jsonl` |
| tables | `scripts/report.py` | `runs/report.md` |

Conditions: `s0` text only; `2` KB and text; `2r` = `2` and the instruction to go back to the KB after a passage;
`2f` = `2` with the missing facts of the question put into the KB.

CPU check without a model: `MOCK_LLM=1` (a scripted agent and a hashing index; its numbers mean nothing).

## Sources

- Wikidata5M: Wang et al., KEPLER, TACL 2021; copy `intfloat/wikidata5m`.
- 2WikiMultiHopQA: Ho et al., COLING 2020 (Apache-2.0); copy `voidful/2WikiMultihopQA`. `resources/dev_ids.json.gz`:
  Wikidata ids of the questions and accepted other names of the answers, from the authors' release with ids
  (`scripts/make_ids.py`).
- `resources/titles.xz`: which of an entity's listed names is the title of its page, from the Wikipedia of August 2019
  in KILT (`scripts/make_titles.py`). The release lists names in no order ("united stated" comes first for the United
  States).
