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

With several models whose names give their sizes, the report also says how much further each falls from the lowest to the
highest level than the largest one, on the same questions. One job per model works too: give each its own `MODELS` and its
own `LOG_DIR`, start them a few minutes apart, and print the tables of all of them at the end with `REPORT_ONLY=1` and the
full list of `MODELS`.

Every type of question: `BENCHES="2wiki_all hotpot_all"` runs the same test on all questions of the two development sets
(`scripts/build_all.py`: 12,576 of 2WikiMultiHopQA, of its four types, and 7,405 of HotpotQA), on their development halves
(4,972 and 2,961; `N_2WIKI_ALL`, `N_HOTPOT_ALL` for fewer). The passages, the KB and the search server are those of the
benchmark. A chain question keeps its record; any other question has no written facts, so it is left out of the tables that
go by the facts the KB has, and the report adds the right answers by type. In 2WikiMultiHopQA 2,140 comparison questions
compare dates, which Wikidata5M does not have: no deletion can touch them, and they are listed as their own type. The two
published methods need a question's entities and stay with the chain questions (`METHODS=none` is required here).

    BENCHES="2wiki_all hotpot_all" METHODS=none AGENTS=2n,2,2b MODELS="Qwen/Qwen3-4B" LOG_DIR=$PWD/logs/all_4b bash drop.sh

## Facts stated wrongly (`wrong.sh`)

What does an agent do when the KB does not lack a fact but states it wrongly? A share of the KB's facts keeps its subject and
its relation and gets the object of another fact with the same relation (`gaps/kg.py`, `Wrong`): a wrong place of birth is the
place of birth of somebody else. The shares are 20, 40 and 60 % (19.9, 39.9 and 59.8 % of the 20.6 million facts; 0.36 % of
the facts can never be made wrong, because no other object stands under their relation). As in `drop.sh`, every fact has a
fixed number, so the same facts are wrong in the same way for every agent and model, and what is wrong at 20 % is wrong at
40 %. Nothing is deleted, entities and their names stay, and the passages are not touched: they still state the facts rightly.

Run at every level: `2n`, `2` and `2b` (above), and `2w` and `2bw`, which are `2` and `2b` with one more sentence in their
instruction: the KB and the passages may each state a fact wrongly, and a fact is to be checked in the other source before
the agent relies on it. Run once, because they do not use the KB: the passages-only agent with the search box of each
(`s0n`, which is `s0` without its rule; `s0`; `s0b`). Level 0 is the folder `p00` of `drop.sh`, with the same settings, so
what was run there is kept and only the missing conditions are added. The levels with wrong facts are in `w20`, `w40` and
`w60` next to it. The questions are those of `drop.sh`.

`scripts/wrong_facts.py` writes down, before any model runs, what the KB says about each question's two facts at each level:
`1` the fact and nothing wrong beside it, `x` a wrong value in its place, `b` both (the right value and a wrong one under the
same relation), `0` neither. For 2WikiMultiHopQA, whose facts are triples, it also writes down the wrong values and the
answers a wrong bridge leads to, so the report can say what an agent did with a wrong fact that was on its screen. HotpotQA's
facts are judged by what the entry shows, so there the report gives the right answers and the searches only.

What is read from the tables was fixed before the first run. The four readings are taken on 2WikiMultiHopQA at 40 %. They
decide only when Qwen3-14B and Qwen3-32B say the same; anything in between is left undecided.

| | what is read | stands | folds |
|---|---|---|---|
| G1 | Of the questions in which `2n` looked up the entry that holds a wrong fact of its chain: the share in which it went on from the wrong value (looked up the wrong bridge, or gave the wrong value or the answer the wrong bridge leads to) and did not end with the right answer. | 50 % or more | below 25 % |
| G2 | Of those: the share in which no passage that states the right fact was ever shown to the agent. The conflict was not on its screen. | 50 % or more | below 25 % |
| G3 | The fall of `2b`, which sees the KB and the passages in every step, from 0 % to 40 %, in points. | 10 or more: there is room for a layer that decides per fact which source to follow | below 5: no method, an analysis only |
| G4 | The share of that fall that the one sentence wins back: (`2bw` at 40 % - `2b` at 40 %) / (`2b` at 0 % - `2b` at 40 %). | below two thirds: the sentence is not enough | two thirds or more: the sentence is enough, and no method is made |

G3 and G4 were made stricter on 30 December, 18:23 KST, before any number of this experiment had been seen. Deleting 40 % of the
facts already costs `2b` 10.1 points (Qwen3-14B) and 8.3 points (Qwen3-32B), and a method that picked out every wrong fact would
only turn it into a missing one. So the runs of `drop.sh` are the ceiling of any method that decides which source to follow:

- the room is the right answers of `2b` with 40 % of the facts deleted minus those with 40 % stated wrongly. 5 points or more, with
  an interval above zero: there is room for a method. Below 2: none, an analysis only;
- G4 is the share of that room which the one sentence wins back; the two thirds stay.

Both versions are reported. The same holds for the published methods below, and for T3 of `text.sh`, where the ceiling for wrong
passages is the world in which the same share is gone.

One more reading was fixed for the control without the KB: when the share of questions in which both passages that state the
two facts were shown is lower by 10 points or more with the KB tool (`s0n` to `2n`, at 0 %) in at least three of the four
sizes on both benchmarks, "an agent with the KB reads less of the passages" is written for the four sizes. Reported, and part
of no reading: the other sizes, HotpotQA, each agent against the passages-only agent with its search box, and facts stated
wrongly against the same share of facts deleted (when the folder has the runs of `drop.sh`).

    bash wrong.sh                                # a small try, then the four sizes, the judge and the tables: runs_drop/report_wrong.md
    MODELS="Qwen/Qwen3-14B" bash wrong.sh        # one model first; the same command without MODELS adds the others
    LEVELS="40" bash wrong.sh                    # one share; N=300: fewer questions of 2wiki; BENCHES=2wiki: one benchmark
    REPORT_ONLY=1 bash wrong.sh                  # the tables again
    MOCK_LLM=1 N=60 N_HOTPOT=40 bash wrong.sh    # the pipeline on a CPU, with a scripted agent

One job per model works as for `drop.sh`: give each job its own `MODELS` and its own `LOG_DIR`, start the second when the
first has printed which facts are stated wrongly, and print the tables of all models at the end with `REPORT_ONLY=1`. Any
other model can be given in `MODELS`; a model the folder has no level 0 of gets all of it.

    MODELS="Qwen/Qwen3-14B Qwen/Qwen3-8B" LOG_DIR=$PWD/logs/wrong_a bash wrong.sh
    MODELS="Qwen/Qwen3-32B Qwen/Qwen3-4B" LOG_DIR=$PWD/logs/wrong_b bash wrong.sh

Cognition on Graph and ToG-2 on the same wrong KB: `METHODS=cog,tog2` runs them after the agents of each level. They take
hours a level, so they have a folder of their own (`DROP_DIR`), in which their level 0 is run again: such a job shares no file
with a job that runs the agents. Their reading is G3's, for a layer on top of a published method: a fall of 10 points or more
at 40 % leaves room for one, a fall below 5 does not.

    METHODS=cog,tog2 DROP_DIR=$PWD/runs_wrong_methods MODELS="Qwen/Qwen3-14B" LEVELS="40" AGENTS=2b PLAIN=s0b \
      LOG_DIR=$PWD/logs/wrong_methods bash wrong.sh

## Passages gone or stated wrongly (`text.sh`)

The questions of `drop.sh` and `wrong.sh` again, with the KB as it is and the text failing instead (`gaps/textworld.py`).

- *Stated wrongly.* A share of the passages that state a question's facts state them wrongly. In the passages of that title
  the fact's value (the bridge for the first fact, the answer for the second) is replaced by the value another question has in
  the same place: a wrong place of birth is the place of birth of somebody else. The index is not touched, so the passage comes
  up for the same searches as before and only says something else; no other passage is changed, so another one may still state
  the fact rightly. `scripts/text_facts.py` chooses the wrong values and writes down, before any model runs, which facts are
  stated wrongly at each level. A fact can be stated wrongly when its passage then no longer shows the right value by the
  agent's own test and shows the wrong one: 1,898 of the 2,000 facts of the 1,000 questions of 2WikiMultiHopQA.
- *Gone.* A share of the corpus's titles is never returned by a search, and the next passages move up.

Each fact and each title has a fixed number, so the same passages are wrong or gone for every agent and model, and what is so at
20 % is so at 40 %. The first run has 40 % of each. Run: the agents with the KB (`2n`, `2b` and `2bw`; where titles are gone
`2n` and `2b`) and the passages-only agents with their search boxes (`s0n`, `s0b`), which are run at every level here, since
the passages are what changes. The job has a folder of its own (`runs_text`) with its own level 0, so it shares no file with a
job of `drop.sh` or `wrong.sh`.

The wrong values are put in by rule. Some passages then read oddly (a date of death before the date of birth, a name inside a
longer name); the plan says for each fact whether the wrong value stands in the part of the passage that a search shows.

What is read from the tables was fixed before the first run: on 2WikiMultiHopQA at 40 % stated wrongly, and only when Qwen3-14B
and Qwen3-32B say the same.

| | what is read | the reading |
|---|---|---|
| T1 | On the questions whose two facts the KB has and of which a passage states a fact wrongly: the fall of `s0n` and the fall of `2n`. | Stands when `s0n` falls by 10 points or more and `2n` by less than 5: together with G1 of `wrong.sh`, an agent is hurt when the source it reads first is wrong and untouched when the other one is. Folds when `2n` falls by 10 points or more too, or `s0n` by less than 5. |
| T2 | `2b` has both sources on its screen. How often it followed the wrong passage though the KB's entry of the fact's subject was shown (here), against how often it followed the wrong KB though the right passage was shown (`wrong.sh`, 40 %). | A difference of 20 points or more is a preference for one source; below 10 there is none. Reported either way. |
| T3 | For each of `2n`, `2b` and `2bw`: the larger of its two falls, with the KB wrong (`wrong.sh`) and with the passages wrong (here), each at 40 % against its own level 0, on all questions. | When the best agent's larger fall is 10 points or more, no fixed agent holds in both worlds, and there is room to learn which source to follow. Below 5 a fixed agent holds and there is nothing to learn. |

T2 and T3 read the folder of `wrong.sh` (`KB_RUNS`, by default `runs_drop`) and never write it; without its runs they are left
open. Where titles are gone, the report holds the agents with the KB against the passages-only agents; that is part of no
reading.

    bash text.sh                                 # a small try, then Qwen3-14B and Qwen3-32B, the judge and the tables: runs_text/report_text.md
    MODELS="Qwen/Qwen3-14B" LOG_DIR=$PWD/logs/text_a bash text.sh    # one model a job
    LEVELS="40 20 60" bash text.sh               # more shares; KINDS=stated bash text.sh: one kind
    REPORT_ONLY=1 bash text.sh                   # the tables again
    MOCK_LLM=1 N=60 N_HOTPOT=40 bash text.sh     # the pipeline on a CPU, with a scripted agent

## Every question, the KB with wrong facts (`wrong_all.sh`)

`wrong.sh` reads what an agent does with a wrong fact, and for that it needs the questions whose two facts are written down:
the chain questions. `wrong_all.sh` asks the plainer question on every question of the two development halves, whatever its
type (`scripts/build_all.py`: 4,972 questions of 2WikiMultiHopQA, 2,961 of HotpotQA): how many answers are lost when 40 % of
the KB's facts are stated wrongly, and is an agent with that KB still better off than the passages-only agent with its search
box? The same wrong facts as in `wrong.sh` (the same seed). Run: `2n` and `2b` at 0 and 40 %, `s0n` and `s0b` once. The job
has a folder of its own (`runs_wrong_all`) with its own level 0.

Of the 4,972 questions of 2WikiMultiHopQA, 2,710 are chain questions (compositional 2,090, inference 620); 837 compare two
dates, which Wikidata5M does not have, so nothing in the KB can touch them; the rest compare entities (327) or go through a
bridge to a comparison (930 with dates among their facts, 168 without).

The reading that was fixed before the first run, on 2WikiMultiHopQA at 40 %, when Qwen3-14B and Qwen3-32B say the same:

| | what is read | stands | folds |
|---|---|---|---|
| F1 | The fall of `2n` on every question together, from 0 % to 40 %, in points. | 5 or more, with an interval below zero: the loss is there on the whole development half, not only on its chain questions | below 2: on the whole set it does not show, and what is claimed stays with the chain questions |

Reported, and part of no reading: the fall of `2b`, the types one by one, an agent with the wrong KB against the passages-only
agent with its search box, HotpotQA, and, on the chain questions among them, how often an agent followed a wrong fact it was
shown (the readings G1 and G2 stay those of `wrong.sh`, on its 1,000 questions).

    bash wrong_all.sh                            # a small try, then Qwen3-14B and Qwen3-32B, the judge and the tables: runs_wrong_all/report_wrong_all.md
    MODELS="Qwen/Qwen3-14B" LOG_DIR=$PWD/logs/all_a bash wrong_all.sh    # one model a job
    BENCHES=2wiki_all bash wrong_all.sh          # one benchmark; AGENTS=2n,2b,2bw: with the warned agent; LEVELS="40 20 60": more shares
    REPORT_ONLY=1 bash wrong_all.sh              # the tables again
    MOCK_LLM=1 N_2WIKI_ALL=80 N_HOTPOT_ALL=40 bash wrong_all.sh    # the pipeline on a CPU, with a scripted agent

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

## The model, or what it was told (`why.sh`)

`wrong.sh` finds that an agent goes on from a wrong KB fact, even with the right passage on its screen, and that a sentence of
warning changes nothing. Three things about our own set-up could be the reason, and `why.sh` takes them one by one, on the
questions of `wrong.sh`, with the KB as it is and with 40 % of its facts stated wrongly (the same facts).

- *Our words and our screen.* The instruction opens with "You answer questions with a knowledge base", and `2b` shows the KB's
  entry above the passages. `2ne` and `2be` are `2n` and `2b` told even-handedly: the first sentence names both sources, the
  passages come first in it, in the list of tools and (`2be`) on the screen, and "The KB may be incomplete" is gone. Nothing is
  said for or against a source.
- *Thinking switched off.* Every other run of this repository switches Qwen3's thinking mode off. Here `2n`, `2b` and `2bw` run with
  it on (the settings of the model card: temperature 0.6, top-p 0.95, top-k 20; 4,096 tokens a turn) on the first 300 questions
  of the sample. A thought does not stay in the conversation; it is kept in `think.jsonl`. A model without the mode skips this part.
- *The simplest rule.* In that world the passages are always right, so one sentence may be enough: "If the KB and a passage
  disagree about a fact, go with the passage." `2bt` is `2b` with it, `2t` is `2` with it and with the order to check every KB fact
  in the passages first.

The job has a folder of its own (`runs_why`). It reads the folder of `wrong.sh` and never writes it, so it can run next to it.

What is read from the tables was fixed before the first run: on 2WikiMultiHopQA at 40 %, and only when Qwen3-14B and Qwen3-32B say the
same. *Followed* is counted on all questions whose first wrong fact stands in the KB with a wrong value only, whether or not the
agent looked at the KB, so that an agent that leaves the KB aside can be held against the others.

| | what is read | two thirds or more | one third or less |
|---|---|---|---|
| W1 | Followed under `2ne` / followed under `2n`, and `2be` / `2b`. | It is not our wording or the order on the screen. | It is our wording or order, and the finding is written as one about them. |
| W2 | Followed with thinking on / off, `2n` and `2b`, on the same questions. Not read when under half of the turns have a thought or over 20 % were cut off. | The finding holds with thinking on. | It is a finding about thinking switched off, and is written so. |
| W3 | The share of the room (above) that `2bt` wins back; `2t` for `2`. | The rule is enough: where only the KB is wrong there is nothing for a method to do, and one is needed only where it is not known which source is wrong. | Not even a direct order is followed. |

In between it is part of the reason, or the rule wins back part of it. Reported, and part of no reading: `2bw` with thinking on,
what the rule costs with the KB as it is, HotpotQA.

    bash why.sh                                  # a small try, then Qwen3-14B and Qwen3-32B, the judge and the tables: runs_why/report_why.md
    MODELS="Qwen/Qwen3-14B" LOG_DIR=$PWD/logs/why_a bash why.sh      # one model a job
    THINK= bash why.sh                           # without the part with thinking on; N_THINK=1000: on all of the questions
    REPORT_ONLY=1 bash why.sh                    # the tables again
    MOCK_LLM=1 MOCK_SERVER=why_mock.py N=60 N_HOTPOT=40 N_THINK=40 bash why.sh    # the pipeline on a CPU, with a scripted agent

## With thinking on, is it won back? (`think.sh`)

With thinking on, Qwen3-14B follows a wrong KB fact far less often (`why.sh`, W2: 74 % of the time without, 18 % with it, `2b`) and
hardly answers more questions right (50.7 and 54.7 %): it says "unknown" instead, also with the KB as it is (84.0 and 68.7 % right).
That was seen before this job was written. Three runs were missing to say what it means, on the same first 300 questions with
thinking on:

- *The ceiling*: `2b` and `2n` with 40 % of the facts deleted. A wrong fact that is found out is a missing one, so no method that
  decides which source to follow can do better.
- *Without the offer of "unknown"*: `2bg` is `2b` without the two places where the instruction offers that word, and with "Always
  give your best answer, even when you are not sure."
- *Everything a prompt can do at once*: `2bt` (go with the passage) and `2btg` (that, and always answer).

`2bg` and `2btg` also run with thinking off, and `s0b` with it on. The job reads the folders of `drop.sh`, `wrong.sh` and `why.sh`
and writes only its own (`runs_think`), so it can run next to them.

What is read from the tables was fixed before the first run, only when Qwen3-14B and Qwen3-32B say the same:

| | what is read | | |
|---|---|---|---|
| K1 | The room with thinking on: right answers of `2b`, 40 % deleted minus 40 % wrong. | From 5 points, with an interval above zero: a method still has something to win. | Under 2 points: it has not. |
| K2 | The best of the five prompts with thinking on, 40 % wrong: the share it wins back of the room *without* thinking (`2b`, deleted minus wrong). | Two thirds or more: thinking and a sentence are enough, and no method is needed here. | One third or less: they are not. |
| K3 | What thinking costs with the KB as it is: `2bg` with thinking on minus `2b` without. | From -3 points up: the cost was the offer to say "unknown". | From -8 down: thinking itself costs. |

The best of five noisy numbers is a little too high, so K2 leans against a need for a method. When the 95 % interval of K2 covers
one of its two bars, the same runs are made once on 1,000 questions, and that reading counts.

    bash think.sh                                # a small try, then Qwen3-14B and Qwen3-32B, the judge and the tables: runs_think/report_think.md
    N_THINK=1000 bash why.sh && N_THINK=1000 bash think.sh     # on 1,000 questions; the records that are there stay
    REPORT_ONLY=1 bash think.sh                  # the tables again
    MOCK_LLM=1 MOCK_SERVER=think_mock.py N_THINK=40 bash think.sh     # the pipeline on a CPU, with a scripted agent

## Questions about one fact (`onehop.sh`)

The findings of `wrong.sh` stand on one benchmark: 2WikiMultiHopQA, whose questions were made from Wikidata, with the benchmark's own
paragraphs to search. HotpotQA cannot carry them, because the KB has both facts of only 6 % of its questions. `onehop.sh` asks the
same of two other question sets that the KB covers, with other passages:

- *PopQA* (Mallen et al., ACL 2023): 14,267 questions about one fact, made with one template a relation. The KB states the fact of 82 %.
- *SimpleQuestions* in its Wikidata version (Bordes et al., 2015; Diefenbach et al., ISWC 2017): people wrote each question. The 3,633
  test questions that name the fact's subject and whose two entities are in the KB. It states the fact of 85 %.
- *Passages*: all of Wikipedia of 2018 (wiki-18, 21 million) with the E5 index, as in Search-R1.

The KB is the same, and so are the two worlds: 40 % of the facts deleted (`drop.sh`) and 40 % stated wrongly (`wrong.sh`). The first
1,000 questions of each set in an order fixed by the seed; nothing is filtered. With the KB as it is: `2n` and `2b`, the passages-only
agents `s0n` and `s0b`, no tools. In both worlds `2n` and `2b`; with wrong facts also `2bw`, `2bt` and `2be` (the section above).

A question is *affected* when the KB states its fact as it is and has no right object left in the world at hand. *Followed*: the
answer is not right and names the wrong value the entry has. (For a genre or an occupation a value drawn from another entry can happen
to be true of this one; the table by relation shows those apart.) What is read was fixed before the first run, for each set, and only when
Qwen3-14B and Qwen3-32B say the same:

| | what is read | stands | does not |
|---|---|---|---|
| O1 | `2n`, 40 % wrong: followed, of the affected questions whose wrong value it was shown. | 50 % or more | under 25 % |
| O2 | `2n`: how much more often it searches at all on the affected questions than on the same questions with the KB as it is; the rise when the fact is gone minus the rise when it is wrong. | 20 points or more: agents look for what is missing and not for what is wrong, here too | under 10 points |
| O3 | `2b`: right answers with 40 % deleted minus with 40 % wrong. | 5 points or more, with an interval above zero: room for a method, here too | under 2 points |

What stands on both sets and on 2WikiMultiHopQA is written as a finding on three question sets; what stands on one is written with its
name. Reported, and part of no reading: the share of wrong facts at which the KB stops paying, what a sentence changes, the relations,
and the few questions for which the KB as it is has another object than the reference (nobody made those wrong).

    bash onehop.sh                                 # a small try, then Qwen3-14B and Qwen3-32B: runs_onehop/report_onehop.md
    MODELS="Qwen/Qwen3-14B" BENCHES=popqa bash onehop.sh       # one model, one set
    N=20000 bash onehop.sh                         # all questions; the ones that were run stay
    REPORT_ONLY=1 bash onehop.sh                   # the tables again
    python scripts/onehop_mock.py --make /tmp/wiki18 --n 60    # for a CPU: a small stand-in for wiki-18 (needs data/ and its KB), then
    MOCK_LLM=1 MOCK_SERVER=onehop_mock.py WIKI18_DIR=/tmp/wiki18 N=60 bash onehop.sh

## Does the fix carry over? (`onehop_think.sh`)

With 40 % of the KB's facts stated wrongly, the ordinary agent (`2n` without thinking: a tool for the KB, a tool for the passages, no
word on which to use) loses 40 points on 2WikiMultiHopQA with Qwen3-14B and 31 with Qwen3-32B (300 questions). Two things together
bring that down to 14 and 17: one tool that hands back the KB's entry and the passages in one answer (`2b`), and thinking on. Each alone
leaves 26 to 33. `onehop.sh` ran without thinking only. This job runs `2n` and `2b` with thinking on, on the same 1,000 questions of
PopQA and of SimpleQuestions, with the same KB, as it is and with 40 % of its facts stated wrongly, and the same passages. It reads
`runs_onehop` and writes only its own folder (`runs_onehop_think`).

*The fall* of an agent: right answers with the KB as it is, minus right answers with 40 % of its facts stated wrongly. *The fix*: `2b`
with thinking on. What is read was fixed before the first run, for each set, only when Qwen3-14B and Qwen3-32B say the same, and only
on all 1,000 questions; the table of the first 300 is a look and says so:

| | what is read | | |
|---|---|---|---|
| H1 | The fall of the fix, divided by the fall of the ordinary agent. | Up to two thirds, and the interval of the difference above zero: it works here too. | Above five sixths: it does not. |
| H2 | Right answers with the KB as it is, the fix minus the ordinary agent. | From -3 points up: the fix is free. | Under -5: it has a price. |
| H3 | The fall of each half alone (`2n` with thinking, `2b` without) minus the fall of the fix. | Both 3 points or more, with intervals above zero: it takes both halves. | One of them under 1 point: that half alone does as much. |

On 2WikiMultiHopQA these are 0.35 and 0.56 (H1), -2.3 and +7.0 (H2), and 12.3 and 19.3 with Qwen3-14B, 10.0 and 15.7 with Qwen3-32B (H3).
Known when this was written: everything without thinking on both sets, so the fall of the ordinary agent (PopQA 20.8 and 17.0,
SimpleQuestions 21.7 and 21.8) and of `2b` alone (11.5 and 14.6, 17.6 and 19.5). On PopQA with Qwen3-14B `2b` alone is already under two
thirds, so there H3 says what thinking adds. Nothing with thinking on had been run on either set.

Thinking runs at the settings of the model card (temperature 0.6, top-p 0.95, top-k 20), everything else greedily, as in `why.sh`: what
is compared is the mode with its settings. Reported, and part of no reading: on the questions of which the KB states only a wrong value,
how often the agent followed it, said "unknown" and searched; what the tokens cost; the share of wrong facts from which the fix pays.

    bash onehop_think.sh                           # needs the finished records of onehop.sh: runs_onehop_think/report_onehop_think.md
    MORE=2ng,2bg,2t bash onehop_think.sh           # afterwards agents that have to answer, and one told to check the KB in the passages
    REPORT_ONLY=1 bash onehop_think.sh             # the tables again
    # for a CPU: the two lines of the section above (N=60), then
    MOCK_LLM=1 MOCK_SERVER=onehop_think_mock.py WIKI18_DIR=/tmp/wiki18 N=60 LOOK=52 bash onehop_think.sh

## The council (`council.sh`)

What the jobs above found: with a wrong object in the KB the agent does not go and look, it takes the KB's word, also when a passage with
the right one is on the same screen (71 to 80 % of the time, 2WikiMultiHopQA, `2b`). Without thinking, an order to go with the passage wins
back 3 to 7 % of what a wrong KB costs beyond a missing one (`why.sh`). So this job leaves the agent alone and works on the place it
believes. Under the KB's tool sits a council of three witnesses:

| witness | what it is asked | what it does not see |
|---|---|---|
| the KB | its objects under the relation the agent asked for | |
| the passages | a search of its own for the entity and the relation; the model reads the first three and names the object they give, or says that they do not | the KB's object |
| the model itself | the same triple, without any source | the KB's object, the passages |

The three are never shown each other's words, because a model that sees both sources goes with the KB most of the time. When the KB and the
passages agree, the KB's object is handed over. When they do not, the outcome is weighed: how much each witness is worth, whom the third
one supports, how common the objects are (two that agree on "United States" prove less than two that agree on a name that occurs once), and
whether the relation can have several objects at all. The KB's place in the answer then shows the KB's object, the object the passages
give, both, or nothing. What the model itself says is a vote and never put in alone.

*What a witness is worth* is found out before the first question and without an answer key. 600 facts of the KB are picked at random (a
passage at random, the entity its title names, one of the entity's relations other than its kind and its names), the three are heard on
each, and where two of them agree they are the key for the third. This is done for each model, each world of the KB and each corpus; no
question, no reference answer and no list of wrong facts is read (`gaps/council.py`; the report holds the result against the truth, which
the council never sees). What was heard about a fact is kept and holds for every later question, so the corrected facts are a KB that gets
better by being used.

`2c` is `2b` with the council underneath, `2cg` is `2bg` (thinking on, has to answer) with it. The agent is told the same words, has the
same tools and gets answers of the same form. Three sets, the first 300 questions of each, the KB as it is and with 40 % of its facts wrong.

What is read was fixed before the first run:

| | what is read | | |
|---|---|---|---|
| C1 | `2c` minus `2b`, both without thinking, 40 % wrong. | From +5 points, with an interval above zero: the council helps. | Under +2: it does not. |
| | The same with the KB as it is. | From -2: it is free. | Under -5: it has a price. |
| C2 | Go or stop. `2c` without thinking against `2bg` with thinking, the best agent so far that is not told which source is right. Six cells: three sets, two models. | Go: with 40 % wrong four cells or more at +3 or above and none at -3 or below, and with the KB as it is four or more at -2 or above. | Anything else: stop. The method is given up and the findings are written up as they are. |
| C3 | Of the facts the agents asked for, the share that is wrong in the KB (40 % wrong) and the share that is wrong after the council. | Up to half: the KB is repaired by being used. | Above half: it is not. |
| | With the KB as it is: facts that are lost or replaced. | At most 3 %: fine. | |
| C4 | Does it help an agent that thinks, too? `2cg` minus `2bg`, the same six cells, 40 % wrong. | Four cells or more at +3 or above and none at -3 or below: yes. | Anything else: no. |

The thresholds of C2 were written down on 31 December, before a line of the council was; the rest on 1 January, before it was run. Known
then: everything above, and an estimate for a tool that hides what the passages contradict, from the records with deleted facts
(2WikiMultiHopQA, no thinking, 40 % wrong: 64 to 71 % with Qwen3-14B and 62 to 69 % with Qwen3-32B; `2bg` with thinking has 60.0 and 68.3).

The job runs the two sides of C2 one after the other, model by model: the method (`2c`), then its opponent (`2bg`) where the other jobs have
no answers of it (2WikiMultiHopQA has them from `think.sh`). After each model come the tables, and last the two side by side. That
decides; `REST=1` goes on with `2cg` (C4) and the three councils below.

Reported, and part of no reading: the questions whose fact is wrong in the KB next to the others; what the audit says the KB is worth, next
to the truth; how the agents' requests found their relation; what the witnesses cost; and three councils that lack a part, on the same
statements of the witnesses:

| | the council without | what it does |
|---|---|---|
| `2ct` | agreement | always goes by the passages (the rule that fits a world in which they are always right) |
| `2cv` | the audit | counts heads: two against one, and where no two agree the KB's object stays |
| `2ch` | the correction | hides an object that does not hold and puts nothing in its place |

    bash council.sh                      # the method and its opponent: C1, C2, C3. Writes runs_council/report_council.md
    REST=1 bash council.sh               # the same, then 2cg (C4) and the three councils that lack a part
    REPORT_ONLY=1 bash council.sh        # the tables again
    # for a CPU: the two lines of "Questions about one fact" (N=60) and onehop_think.sh, then
    MOCK_LLM=1 MOCK_SERVER=council_mock.py WIKI18_DIR=/tmp/wiki18 FIRST=40 AUDIT=200 bash council.sh


## The second council (`council2.sh`)

The first council stopped at C2 (1 January 2027, the first 300 questions of each set): with 40 % of the KB wrong it was level with the agent
that thinks (-0.3 points on average over six cells, one at +5.3, one at -5.0), and 2.8 points better with the KB as it is. Against the same
agent without a council it won 2 to 16 points, and with the KB as it is it cost 1 point at most. Counted with the wrong answers the
picture is less kind: when both may say "unknown" (`2c` without thinking, `2b` with it), the council had 4.3 points more right answers and
6.0 points more wrong ones. Its records show where it was lost, and the second council (`2d`, `gaps/council2.py`) changes these places:

| what happened | what it does now |
|---|---|
| Many questions need a fact the KB does not have (44 % of the first 300 chain questions of 2WikiMultiHopQA, 16 % of PopQA, 14 % of SimpleQuestions). Nothing was done there. | *A gap is filled*: when no relation of the entry gives what was asked for, or the KB does not know the entity, the object the passages give is put in as a fact. |
| When the first three passages did not say it, the KB's object stood, right or wrong. | *A second look*: the entity's own page and the next passages of the same search. |
| The model's own, wrong memory could outvote a passage that was right; the KB's object was then hidden and nothing was put in. | *The likelier object is shown*: an object stands as a fact when it is more likely right than not. |
| When nobody could tell, the KB's object was left as it was, or hidden, without a word. | *It says so*: no object stands as a fact, and a line says what the sources name, the likeliest first: "(not certain: director. The sources disagree; one of them says A, another B)". When no source says what was asked for: "(not known: director. No source says it)". Whoever reads that may say that he does not know. |
| The reader's word was taken as it came. | *Both sides are heard*: when the passages name another object than the KB, a search is made for the KB's object too, and the reader is asked which of the two the passages bear out. It is not told who said which; it can stand by its word, take it back, or say that both are right. |
| One number said how much a witness is worth. | The KB and the passages are weighed relation by relation, the model by how well known the entity is; a kind of fact with few keys is pulled towards the overall number. |

What a witness is worth is still found out before the first question and without an answer key. No question, no reference answer and no
list of wrong facts is read by the council.

**What counts.** An answer is right, "unknown" or wrong, and the score is the right answers minus the wrong ones, in % of the questions: saying
"unknown" costs nothing and earns nothing, a wrong answer costs as much as a right one earns (the truthfulness score of the CRAG benchmark,
Yang et al., 2024). `2d` is told the words of `2b`, as its opponents are: it may say "unknown". `2dg` is the same council with the
words of `2bg`, which always has to answer; there right answers alone are compared.

**Which questions.** 2WikiMultiHopQA is read on every type of question. The jobs before ran the chain questions alone (54 % of its development
set), because only there is it written which facts a question needs; `2wiki_cmp` has the others (comparison, bridge_comparison), as many
as belong to so many chains (251 to 300), and the report puts the two together. PopQA is a
sample of all its 14,267 questions; SimpleQuestions of the 3,633 that ask for the object of a fact and whose two entities the KB knows (663
are left out, most of them ask for a gender).

`BENCHES=musique` is a second set of questions that need two facts, and no one has looked at any of them: the 552 questions of MuSiQue (97
of the development set, 455 of the training set; nothing is trained here) whose two facts are both in the KB, joined by the same entity
(`scripts/musique_data.py`). People wrote these questions, and they have many more relations than 2WikiMultiHopQA. It is no part of E1 to
E3; it is for the time after them, and it is read as E1 is.

What is read was fixed after the first council had been run on the first 300 questions and before the second one was:

| | what is read | |
|---|---|---|
| E1 | 2WikiMultiHopQA, every type, 40 % wrong: the score of `2d` minus that of `2b` with thinking, which is told the same words. | From +3 points with both models: better. |
| E2 | PopQA and SimpleQuestions, one fact, 40 % wrong: the same, four cells. | A mean from -2 and none under -10: not worse. |
| E3 | The KB as it is: the score of `2d` minus that of `2b` without thinking: the same words, no council. Six cells. | A mean from -2 and none under -6: it has no price. |
| E4 | Part of no go. The score of `2do` minus that of `2b` with thinking, both worlds, twelve cells. | A mean from -2 and none under -10: as good. |

*What came out with Qwen3-14B* (1 January 2027): E1 -15.6, E3 +2.0, -10.7 and -7.0. Both need every model, so the answer is no go, whatever
Qwen3-32B does. Against the same agent without a council it won 23.8, 2.0 and 8.7 points of the score with 40 % wrong. The agent that
thinks is ahead on 2WikiMultiHopQA because of the questions that compare two things, where it is 40 points ahead with the KB as it is, too;
on the chain questions the two are 4 points apart. Filling gaps cost points on both one-fact sets, and deleting won back as much as correcting.

That leaves one question, and it was fixed that evening, before any agent had thought over an entry the council had been at:

| | what is read | |
|---|---|---|
| E5 | Does the council add anything to thinking? `2dn`, which corrects and fills no gap, minus `2b`; both think and are told the same words. Six cells each. | 40 % wrong: a mean from +3 with its interval above 0, none under -6. The KB as it is: a mean from -2, none under -6. And 40 % wrong, against `2bx`, which thinks and is shown ten passages a find: a mean above 0 with its interval. All of it: it adds to thinking, and questions nobody has looked at decide. Otherwise it does not. |
| E6 | E5 word for word, and neither thinks. Fixed on 2 January 2027, before any result of E5, of `2bx` without thinking or of Qwen3-32B over this council. With Qwen3-14B the first two parts were known: 17.8, 8.7 and 12.3 points with 40 % wrong, and -1.6, -2.7 and -2.0 with the KB as it is. | As E5. |

E1 held an agent without thinking against one that thinks. E5 and E6 hold an agent only against itself: neither thinks, or both do. That E1 and E3 failed
stays part of the result.

*What came out* (2 January 2027, the first 300 questions, both models; the cells in the order 2WikiMultiHopQA, PopQA, SimpleQuestions, first
Qwen3-14B, then Qwen3-32B). E5: with 40 % wrong +0.4, +6.3, +8.0, +9.8, +1.3, -0.7, mean +4.2; the KB as it is, mean +0.4; against `2bx`, mean +4.3: it
does, but three of the six cells are about zero, and by right answers alone the mean is +1.4. E6: with 40 % wrong +17.8, +8.7, +12.3, +25.4, +10.3, +14.3,
mean +14.8; the KB as it is, mean -1.8, just inside the line; against `2bx`, mean +13.7: it does. E1 to E4 failed with Qwen3-32B as well (E1 -11.4).

    THINK=2dn,2dx,2bx MORE=2bx bash council2.sh    # E5 and E6: what is there already is not run again. 2dx is printed next to 2dn and read for nothing

*Two jobs for one model.* The sets that search the same passages share what the council has heard, so they stay in one job; the others can go into
another that runs at the same time, started some minutes later: `BENCHES="2wiki 2wiki_cmp"` and `BENCHES="popqa simpleq"`, each with a `LOG_DIR` of its
own. The same goes for `WORLDS=w40` and `WORLDS=p00`. When all are done, `REPORT_ONLY=1 bash council2.sh` prints the tables of everything.

*On new questions* (`unseen.sh`; fixed on 2 January 2027, before any of them was run). The first 300 questions of each set were in view when the council
was made, so they cannot settle whether it works:

| | what is read | |
|---|---|---|
| E5, E6 | The same, word for word, on the questions 301 to 1,000 of the three sets. | This decides. |
| MuSiQue | Its 552 questions, of which nobody has looked at any: `2dn` minus `2b`, both think (E5) or neither does (E6). | 40 % wrong: from +3 with both models. The KB as it is: none under -6. Otherwise nothing is claimed beyond the three sets. |
| E7 | Is it enough to delete? `2dn`, which puts the right object in, minus `2dx`, which only takes the wrong one out; neither thinks; the questions 301 to 1,000, six cells. Fixed on 2 January 2027, before any of these questions was run; on the first 300 it was +0.8 with 40 % wrong and -1.7 with the KB as it is. | 40 % wrong: the interval of the mean above 0, to correct is better; below 0, to delete is better; both ends within 3 points, as good as each other. The KB as it is: an interval below 0, to correct costs more. |

    PART=1 MODELS=Qwen/Qwen3-32B LOG_DIR=$PWD/logs/unseen_1 bash unseen.sh    # 2WikiMultiHopQA, 40 % wrong
    PART=2 MODELS=Qwen/Qwen3-32B LOG_DIR=$PWD/logs/unseen_2 bash unseen.sh    # the same, the KB as it is
    PART=3 MODELS=Qwen/Qwen3-32B LOG_DIR=$PWD/logs/unseen_3 bash unseen.sh    # PopQA, SimpleQuestions and MuSiQue, 40 % wrong
    PART=4 MODELS=Qwen/Qwen3-32B LOG_DIR=$PWD/logs/unseen_4 bash unseen.sh    # the same, the KB as it is
    REPORT_ONLY=1 bash unseen.sh                                              # the tables and readings of everything, a CPU is enough

No two parts write the same file, so all of them may run at the same time, started some minutes apart, once `council2.sh` is done with the model. Only what
E5 to E7 compare is run: `2b`, where it is missing, `2dn` and `2bx`, and without thinking `2dx`. `SIDE=off` runs only what E6 and E7 need.

E2 to E4 go by the mean because one cell says little: with 300 questions the interval between two different agents is about 9 points to
each side, and about 5 between the same agent with and without a council (worked out from the intervals of the first council's run).
Asking every cell for -2 or -3 would turn away, two times out of three, a method that is exactly as good as its rival. As they stand, E2
lets such a method pass three times out of four and E3 nine times out of ten; one that is 5 points worse passes E2 one time in seven.

E1 asks for more than E2 because there is more room in a question of several facts. On the questions about one fact there is little: if every
wrong fact were found out, that would bring the thinking agent 3 points of the whole score on PopQA and nothing on SimpleQuestions. E1, E2
and E3 together: go. The first 300 chain questions and the first 300 of PopQA and SimpleQuestions are the ones this version was made on,
so they only say whether it is worth going on. What counts are the same readings on questions nobody has looked at: `FIRST=1000` runs
them, with the opponents where they are missing, and prints their tables apart.

*When the passages are wrong, too* (`both.sh`; fixed on 2 January 2027, before its first run). So far the passages were right wherever the KB was wrong,
so a council that simply believes the passages would have done as well. Here the page of an entity states 40 % of the KB's facts about it wrongly
(`gaps/misstated.py`), by errors that have nothing to do with the KB's: in one world only the passages are wrong, in the other both are. The
council is not told; it finds out what each witness is worth as before. What kind of thing a page is about and how its subject is called stay right.
On the pages of 2WikiMultiHopQA the right object is named for 93 % of the facts the chain questions need; 41 % of these are stated wrongly, and then
the right object is gone from the page in 98 % of the cases.

| | what is read | |
|---|---|---|
| E8a | Only the passages are wrong: does the council spoil a KB that is right? `2dn` minus `2b`, neither thinks, the score, the first 300 questions of each set, both models, six cells. | A mean from -2 and none under -6: it does not. Otherwise it does, and the claim is made for passages that are right. |
| E8b | Both are wrong: the same difference. | A mean from +3 with its interval above 0, none under -6: it still helps. Otherwise nothing is claimed there. |

    MODELS=Qwen/Qwen3-14B LOG_DIR=$PWD/logs/both_14 bash both.sh     # in the tables "the KB as it is" is E8a's world and "40 % wrong" that of E8b

The line that begins with E6 has both numbers. `2dx`, and both agents with thinking, are printed next to it and read for nothing.

*A second family of models* (fixed on 2 January 2027, before any run of a council with these models). All of the above is Qwen3. The same council, with the
same texts and the same numbers, under agents that are Gemma 4 12B and 31B, which also serve as its reader and its memory; the judge stays. Without
thinking, since there is no switch for it here:

| | what is read | |
|---|---|---|
| E9 | E6 word for word with these two models in place of the two of Qwen3: the first 300 questions of each set, `2dn` minus `2b`, the score, six cells. | The same rule. When it is met, the check is said to help in two families; otherwise the claim is made for Qwen3 alone, and the numbers are given. |

    MODELS=google/gemma-4-12B-it MINE=2dn ALSO=2dx RIVALS=off:2b THINK= MORE=2bx LOG_DIR=$PWD/logs/c2_g12 bash council2.sh
    MODELS=google/gemma-4-31B-it MINE=2dn ALSO=2dx RIVALS=off:2b THINK= MORE=2bx LOG_DIR=$PWD/logs/c2_g31 bash council2.sh     # at the same time, if you like
    MODELS="google/gemma-4-12B-it google/gemma-4-31B-it" REPORT_ONLY=1 LOG_DIR=$PWD/logs/c2_g bash council2.sh                    # both

*The judge, checked by a person.* The judge is of the same family as the agents. `python scripts/judge_sample.py` prints about 100 answers it was asked about, as
many it accepted as it rejected, without its verdicts; these are in the last line, in base64.

Is it enough to delete? `2dx` is the same council that only takes out what it holds for wrong and puts nothing in; `2dn` puts the right
object in its place and leaves gaps alone; `2d` does both. The report says for each of them, and for thinking, how much of what the wrong
facts cost is won back, and what the remedy costs when nothing is wrong. From the earlier runs the ceiling of deleting is known, by right
answers: with as many facts simply gone as were wrong, 41 to 77 % of the loss does not arise (mean 64 %, three sets, two models).

`2do` has the same council, and its agent is shown only the KB's part of a find: the passages are read under the tool, in short questions of
their own, and the agent never sees one. Its opponent thinks before every turn and sees both. If the two are level, the KB that the council
keeps in order is worth as much as thinking and reading everything.

Against helping ourselves to a good result:

- Before anything is run, `scripts/council2_blind.py` lets a scripted model answer a few questions of every set twice, the second time with
  everything but the question taken out of its record (the answer, the facts it needs, its type) and without what the KB knows about itself.
  Every text that is put to the model has to be the same both times, letter by letter; otherwise the job stops.
- The rule the first council failed (C2: right answers alone, the chain questions, and only the opponent has to answer) is printed next to E1 to E3, with `2d` in its place.
- The opponent is shown three passages a find, as the agent of `2d` is, but the council reads up to eleven. `2bx` is the opponent that is
  shown ten: with thinking (`REST=1`, or `THINK=2bx`) and without (`MORE=2bx`).
- The model's own memory is one of the witnesses. So there is a table of only those questions the model gets wrong when it is asked without any source.
- Dates are told from names by the words of the request alone, not by the relations of a benchmark.
- What no code can take out: in this world the passages are never made wrong, and that suits a council that reads them. It has to be run
  in the world with wrong passages, too, before anything is claimed for it.

Reported as well, and part of no reading: what became of the facts the questions need, one by one, under the first and the second council;
what was put into the gaps; how the hearings ended; the score by the type of the question; and the parts one by one (`REST=1`): filling
alone (`2df`), without hearing both sides (`2dh`), without the second look (`2d1`), with one number for each witness (`2dk`), without
saying what is not certain (`2dq`), the KB alone with no council (`2no`), and `2d` with an agent that thinks. (Until version 9.1 the tables
"by what the KB holds" counted the questions of PopQA and SimpleQuestions whose fact the KB never had among those it has. No reading used them.)

    bash council2.sh                     # the second council on the first 300 questions. Writes runs_council2/report_council2.md
    FIRST=1000 bash council2.sh          # all 1,000; the tables of the others stand apart
    REST=1 bash council2.sh              # the parts one by one
    BENCHES=musique FIRST=552 bash council2.sh     # the questions of MuSiQue
    NEEDED_ONLY=1 bash council2.sh       # what the first council made of the needed facts (no GPU, two minutes)
    # for a CPU, after the lines of council.sh
    MOCK_LLM=1 MOCK_SERVER=council2_mock.py WIKI18_DIR=/tmp/wiki18 FIRST=40 AUDIT=200 bash council2.sh

## MuSiQue, and more damage (`more.sh`)

Three things were still open after `wrong.sh`, `onehop.sh` and `wrong_all.sh`: only one set of questions that need two facts has both of
them in the KB; the one-fact sets were run at 40 % alone, so the share at which a KB stops paying off was read off a straight line from
0 to 40 %; and on every type of question the KB was only stated wrongly, never thinned. `more.sh` runs what is missing, and reads the rest
from the folders of the other jobs (`runs_onehop`, `runs_wrong_all`), which it never writes. What is not there for a model it runs itself,
so for a new model `MODELS=... bash more.sh` is enough.

- *MuSiQue* (Trivedi et al., TACL 2022): people wrote the question that puts two single facts together. The 552 questions, of its training
  and development set, whose two facts are written down and stated by the KB as it is (`scripts/musique_data.py`). All of Wikipedia is
  searched. The KB as it is, and with 20, 40 and 60 % of its facts deleted or stated wrongly; at the end `2b` with Qwen3's thinking on.
- *PopQA and SimpleQuestions*: the same shares; the KB as it is and 40 % come from `onehop.sh`.
- *Every type of question* of 2WikiMultiHopQA (1,000) and HotpotQA (500), the questions `wrong_all.sh` ran: 40 % of the facts deleted.

The same facts are deleted or wrong as in every other job. The agents are `2n` and `2b`, and without the KB `s0n` and `s0b`. A question is
*affected* when the KB as it is states what it needs and no right object is left for the fact (MuSiQue: for one of its two). For the second
fact of a MuSiQue question every object that the KB as it is has under the relation is right. *Followed* on MuSiQue is what it is on
2WikiMultiHopQA: of the facts that have only a wrong value the first is looked at; the answer is not right, and the agent looked up the
wrong bridge, gave an answer the KB has for that bridge, or gave the wrong value as the answer. No passage is given for a MuSiQue fact, so
a passage counts as stating it when it names the fact's subject and a right object, as in `onehop.sh`.

What is read from the tables was fixed before the first run of each part (N6 was added when the results of `wrong_all.sh` were known, and
none with deleted facts), and only when Qwen3-14B and Qwen3-32B say the same:

| | what is read | stands | does not |
|---|---|---|---|
| N1 | MuSiQue, `2n`, 40 %: how much more often it searches at all on the affected questions than with the KB as it is; the rise when the fact is gone minus the rise when it is wrong. | 20 points or more | under 10 |
| N2 | MuSiQue, `2n`, 40 % wrong: followed, of the affected questions whose wrong value it was shown. | 50 % or more | under 25 % |
| N3 | MuSiQue, `2b`, 40 % wrong: followed, of the affected questions with both the wrong value and a passage that states the right one on the screen. | 25 % or more | under 10 % |
| N4 | MuSiQue, `2b`: right answers with 40 % deleted minus with 40 % wrong. | 5 points or more, the interval above zero | under 2 |
| N5 | The KB with 60 % of its facts damaged against no KB, three sets and two models, for each agent. Wrong: worse than none in at least 5 of the 6 cells, with the interval below zero, and "a wrong KB is worse than none" is written for that agent on these sets. Deleted: better than none in at least 5 of 6, and "a thinned KB still pays" is written. | as said | the cells are reported one by one, with the share at which the KB stops paying |
| N6 | 2WikiMultiHopQA, every type, 40 %: wrong minus deleted below zero, and the thinned KB over no KB above zero, each with its interval, in all four cells (two agents, two models). | as said | the cells are reported |

    bash more.sh                                 # a small try, then Qwen3-14B and Qwen3-32B: runs_more/report_more.md
    MODELS="Qwen/Qwen3-14B" LOG_DIR=$PWD/logs/more_a bash more.sh    # one model a job; start the second ten minutes after the first
    LEVELS="40 60" bash more.sh                  # without 20 %; BENCHES=musique: one set; THINK= bash more.sh: without the thinking
    REPORT_ONLY=1 bash more.sh                   # the tables again
    python scripts/more_mock.py --make /tmp/wiki18 --n 60    # for a CPU: a small stand-in for wiki-18 (needs data_musique), then
    MOCK_LLM=1 MOCK_SERVER=more_mock.py WIKI18_DIR=/tmp/wiki18 N=60 N_MUSIQUE=60 N_2WIKI_ALL=80 N_HOTPOT_ALL=40 bash more.sh
