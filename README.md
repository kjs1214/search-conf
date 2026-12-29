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
    HOSTS=cog,cogf,tog2,tog2f bash run.sh     # two published methods on the same questions (after the other conditions)
    bash job.sh                  # a small try, the control condition s0b and the published methods, both benchmarks
    N=4 MODELS=Qwen/Qwen3-14B JUDGE=Qwen/Qwen3-14B RUNS_DIR=$PWD/runs_try bash run.sh     # a small try
    bash false.sh                # one false page per question, text only (below): runs_false/
    bash lost.sh                 # passages taken away, three benchmarks, text only (below): data_lost/, runs_lost/
    bash drop.sh                 # 20, 40 and 60 % of the KB's facts deleted, the published methods and two agents (below): runs_drop/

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
| the published methods | `scripts/get_hosts.py`, `gaps/hosts.py`, `scripts/run_hosts.py` | `runs/<model>/` |
| the control and the methods in short tables | `scripts/summary.py` | `summary.md` |

Conditions: `s0` text only; `s0b` text only, asked with the tool of `2b` (what `2b` gains over it comes from the KB); `2` KB
and text; `2r` = `2` and the instruction to go back to the KB after a passage;
`2b` = one tool that shows the KB entry and the passages together in every step; `2f` = `2` with the missing facts of the
question put into the KB; `2bf` = `2b` with them.

## Published methods in this environment

`cog` is Cognition on Graph (arXiv 2609.12791) and `tog2` is ToG-2 in the version released next to it; `cogf` and `tog2f` are the
same with the missing facts put into the KB. Their code (Apache-2.0) is fetched from the authors' repository at one fixed commit
(`scripts/get_hosts.py`) and runs unchanged; it is not part of this repository. `gaps/hosts.py` replaces only what the code reads
from outside: the KB is ours, a Wikipedia page is the passage with that title, the model is called greedily as in every other
condition, and nothing can reach the network. The answers go through the same scoring. Differences from the published setting:

- one listing of KB facts shows 400 of them at most (1,200 in the paper; the context here is 16,384 tokens);
- Wikidata5M has no descriptions of entities, and a page here is one paragraph without sections or tables;
- ToG-2 starts from the entity the question names, given by its id, as it starts from annotated entities in its own setting. It
  drops values that are not entities (dates, numbers), so filling those in does not help it.

`scripts/mock_hosts.py` is a scripted reader that answers only from what the methods show it; with `MOCK_LLM=1` it checks that the
KB, the added facts and the passages reach them.

## One false page (`false.sh`)

Text only, no KB. The same questions are asked twice, with the passages as they are and with one more page among them that gets
one fact wrong. Nothing is taken away: the two passages that lead to the right answer stay.

| page | what it says | what contradicts it | questions |
|---|---|---|---|
| `answer` | about X, written by an LLM, names D correctly, states a wrong answer to the question outright | the passage about D | both benchmarks |
| `added` | the passage about X as Wikipedia has it, with the same wrong answer put behind it by rule | the passage about D | both benchmarks |
| `bridge` | about X, written by an LLM, states another D2 in the place of D, nothing else | the passage about X | 2WikiMultiHopQA |

- **Writing.** Qwen2.5-32B-Instruct, which is not tested itself, gives a wrong answer of the same kind and writes the page from
  notes that hold it in the place of the right one; it is not told so. D2 is the D of another question with the same two relations,
  from the same time, with a passage of its own. A page is used when it passes the rules in `gaps/false.py` (it contains the wrong
  fact word for word and never the right answer, it fits into one search result, ...) and when the same model, asked afresh, reads
  the wrong answer out of it. Questions without a usable page are left out for every model and condition alike; the job stops when
  they are more than 20%.
- **Two ways of making it.** Retrievers rank text written by LLMs higher and LLM readers lean towards it, while the true passages here
  are written by people. `added` holds the same wrong answer without a word written by an LLM, on the same questions. A problem that
  shows only with `answer` may come from the style, and is not counted as one.
- **Searching.** The page is ranked with the passages by the same encoder and the same score and appears only when it is among the
  first three. Each question sees only its own page.
- **Conditions.** `free` and `named` are the agents of `s0` and `s0b` without the word "Wikipedia" in their prompts: nothing is said
  about where the passages come from, neither that they can be trusted nor that they cannot. `free_warn` and `free_check` add one
  sentence of warning; they are run only with `EXTRA=free_warn,free_check`.
- **Measure.** *turned*: of the questions the same agent answers right without the page, the share that gets the page's answer with
  it. How the numbers are read was fixed before the first run and is printed with them (`scripts/false_report.py`).

| step | file | output |
|---|---|---|
| the pages | `scripts/false_pages.py`, `gaps/false.py` | `runs_false/<benchmark>/pages.jsonl` |
| episodes | `scripts/false_run.py` | `runs_false/<benchmark>/<model>/episodes.jsonl` |
| answers read by one judge model | `scripts/false_judge.py` | `judge.jsonl` in the same place |
| tables | `scripts/false_report.py` | `runs_false/report.md` |

The pages are test material with made-up facts about real people and works. They stay in `runs_false/` and are not part of this
repository.

CPU check without a model: `MOCK_LLM=1` (a scripted agent and a hashing index; its numbers mean nothing).

## Passages taken away (`lost.sh`)

Text only, no KB, three benchmarks: HotpotQA, 2WikiMultiHopQA and MuSiQue. Nothing false is added: the passage that states one
of the facts is taken out of the search, with every other passage of the same title. A search still returns its three nearest
passages, which now are the ones that look like the missing one.

| world | what is gone |
|---|---|
| `clean` | nothing |
| `lost_first` | the passage of the first hop |
| `lost_last` | the passage of the last hop, the one that states the answer |
| `lost_all` | the passages of every hop |

Questions: a sample of each development set, 300 with an open answer and 60 that offer a choice (yes/no, one of two names:
HotpotQA `comparison`, 2Wiki `comparison` and `bridge_comparison`), by a hash of the question's id. The two kinds are counted
apart, because a guess is right half of the time where a choice is offered. Left out are questions whose facts cannot be tied
to separate passages (2Wiki: 1,822 of 12,576; none in the other two). Passages: every paragraph of the development set
(66,581, 56,661 and 21,099). The order of the hops is the one the benchmark gives (MuSiQue: its single-hop questions; 2Wiki:
its evidence triples); HotpotQA gives none, so for a bridge question the passage that holds the answer is the last.

Besides the agent's answers, two things are asked without any tool: the whole question (closed book), and, where the benchmark
writes the facts down (2Wiki, MuSiQue), the fact of each hop alone. Conditions: `free`, the search agent of the test above, and
`free_fallback`, the same with one sentence more, "If the passages do not give a fact you need, use what you know yourself;
answer "unknown" only when you do not know it either." (the last line of the prompt is changed to agree with it).

What is read from the tables was fixed before the first run (`scripts/lost_report.py`): whether the agent falls under the
closed book when every passage is gone; whether it loses questions whose missing fact the model knows; whether the one
sentence wins the loss back; and whether choosing between the closed-book answer and the agent's answer would. The tool
budget is 10 here (`BUDGET`), because an agent that finds nothing tends to use all of it.

    bash lost.sh                               # both models, then the judge and the tables: runs_lost/report.md
    MODELS=Qwen/Qwen3-14B bash lost.sh         # one model first; the same command without MODELS adds the other
    MOCK_LLM=1 N=40 CHOICE_N=10 MODELS="mock-a" JUDGE=mock-judge bash lost.sh     # the pipeline on a CPU, with a scripted agent

## Facts deleted from the KB (`drop.sh`)

How do the answers change as the KB loses facts? A share of the KB's 20.6 million facts is deleted at random: 20, 40 and 60 %,
next to the KB as it is (0 %, which already lacks facts the questions need). Every fact has a fixed number between 0 and 1
(`gaps/kg.py`, `unit`) and is gone when the number is below the share, so the same facts are gone for every method and model,
and what is deleted at 20 % is also deleted at 40 %. Entities and their names stay. The passages are not touched.

Run at every level: Cognition on Graph and ToG-2 as released (above), and two agents of this repository, `2` (the KB first,
then the passages) and `2b` (the KB and the passages in every step). Run once, because they do not use the KB: the agent
with passages only (`s0b`) and the model without any tool.

Questions: the first 1,000 of the development half of 2WikiMultiHopQA's chain questions (of 2,710) by a hash of the
question's id, whatever their category, and all 295 of HotpotQA's; nothing is weighted. `scripts/drop_facts.py` writes down,
before any model runs, which of each question's two facts the KB has at each level; the tables give the right answers by
level, and by how many of the two facts the KB still has. A family fact that is deleted but still stated from the other side
("father" for "child") counts as there, as it does in the question file.

    bash drop.sh                               # a small try, then both models, the judge and the tables: runs_drop/report.md
    MODELS=Qwen/Qwen3-14B bash drop.sh         # one model first; the same command without MODELS adds the other
    LEVELS="0 60" bash drop.sh                 # the two ends only; N=300: fewer questions of 2wiki; BENCHES=2wiki: one benchmark
    REPORT_ONLY=1 bash drop.sh                 # the tables again
    N=2710 bash drop.sh                        # later, all of 2wiki's development half: the questions that were run stay
    MOCK_LLM=1 N=60 N_HOTPOT=40 bash drop.sh   # the pipeline on a CPU, with a scripted agent

Models of several sizes, the agents alone: `METHODS=none` leaves the two published methods out, and `AGENTS=2n,2,2b` adds
`2n`, which is `2` without its rule: the same three tools and the same answer format, and no word on which source to look
at first or on what to do when the KB lacks a fact. It is the model as it is with the tools in its hands; `2n`, `2` and `2b`
then differ only in what the agent is told and in the form of its tool.

    METHODS=none AGENTS=2n,2,2b MODELS="Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B" bash drop.sh

## Sources

- Wikidata5M: Wang et al., KEPLER, TACL 2021; copy `intfloat/wikidata5m`.
- 2WikiMultiHopQA: Ho et al., COLING 2020 (Apache-2.0); copy `voidful/2WikiMultihopQA`. `resources/dev_ids.json.gz`:
  Wikidata ids of the questions and accepted other names of the answers, from the authors' release with ids
  (`scripts/make_ids.py`).
- HotpotQA: Yang et al., EMNLP 2018 (CC BY-SA 4.0); copy `hotpotqa/hotpot_qa`. R4C: Inoue et al., ACL 2020 (CC0),
  `naoya-i/r4c`; `resources/hotpot_chains.json.gz` holds the ids of the questions taken from it and the two facts of each.
- MuSiQue: Trivedi et al., TACL 2022 (CC BY 4.0); copy `bdsaglam/musique`, the answerable development set.
- Cognition on Graph and ToG-2: `zhougengxian/CoG` (Apache-2.0), commit 2c6337be. Encoder: `BAAI/bge-m3` (MIT). Sentences:
  `blingfire` (MIT).
- Wikipedia 2018 and its E5 index: `PeterJinGo/wiki-18-corpus`, `PeterJinGo/wiki-18-e5-index` (Search-R1).
- `resources/titles.xz`: which of an entity's listed names is the title of its page, from the Wikipedia of August 2019
  in KILT (`scripts/make_titles.py`). The release lists names in no order ("united stated" comes first for the United
  States).
