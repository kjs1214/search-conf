"""Two published methods, run in this environment with their authors' code as it is:

cog    Cognition on Graph (arXiv 2609.12791, EMNLP 2026)
tog2   ToG-2 (Ma et al., ICLR 2025), in the version released next to it
cogf, tog2f   the same on the gap questions with the missing facts put into the KB

scripts/get_hosts.py fetches the code (Apache-2.0) at a fixed commit; none of it is copied here and no line of it is
changed. Only what the code reads from outside is replaced, and nothing of it can reach the network any more:
  KB          their full Wikidata of 2024   -> Wikidata5M, the KB of every other condition (class HostView)
  text        Wikipedia as it is today      -> the page with that title among the passages, or the titles our search finds
                                               (class Pages). A page here is one paragraph: no sections, no tables
  model       temperature 0.7               -> greedy, thinking off, like every other condition; a prompt that is asked
                                               again because its answer could not be read is sampled as they do (Talk)
  encoder     BAAI/bge-m3                    the same one
ToG-2 starts from entities that were annotated before; it gets the entity the question names (X), by its id.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import importlib
import json
import os
import queue
import re
import sys
import threading
import time
import types
import zlib
from collections import Counter, defaultdict

import numpy as np

from .agent import facts_of
from .text import is_unknown, key, loose, same_answer_by_rule, strip_paren

HOSTS = {"cog": dict(name="Cognition on Graph", folder="CoG"), "tog2": dict(name="ToG-2", folder="baseline/ToG-2")}
CONDITIONS = {"cog": ("cog", False), "cogf": ("cog", True), "tog2": ("tog2", False), "tog2f": ("tog2", True)}
SAME_NAME = 100          # entities with one name that are offered to the method, those with the most facts first
OF_RELATION = 1000       # entities returned for one entity and relation (the United States are the country of 400,000)
MAX_NEW = (3000, 1024, 256)    # tokens of one answer; less when the prompt leaves no room for more
TOO_LONG = ("context length", "context window", "max_tokens", "too long", "longer than", "too large", "too many tokens",
            "input length", "maximum model length", "max_model_len", "reduce the length")          # as servers word it
DATE_PIDS = {"date of birth": "P569", "date of death": "P570", "inception": "P571"}


class ServerDown(BaseException):
    """The model server does not answer. Not an Exception, so that the methods' own handlers do not swallow it and go on
    without the model: the question is not recorded and runs again."""


# ---- the KB
class HostKB:
    """Wikidata5M with every fact readable from both sides, as the methods' own KB is."""

    def __init__(self, kg):
        self.kg = kg
        self.pids = [f"P{p}" for p, _ in kg.meta["relations"]]
        self.code = {p: i for i, p in enumerate(self.pids)}
        n = len(kg.fact_off) - 1
        subject = np.repeat(np.arange(n, dtype=np.int32), np.diff(kg.fact_off))
        order = np.argsort(kg.fact_obj, kind="stable")
        self.in_sub, self.in_rel = subject[order], kg.fact_rel[order]
        self.in_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(kg.fact_obj, minlength=n), out=self.in_off[1:])
        self._relations: dict[int, tuple] = {}

    def degree(self, row: int) -> tuple[int, int]:
        return int(self.in_off[row + 1] - self.in_off[row]), self.kg.n_facts(row)

    def relations(self, row: int) -> tuple[Counter, Counter]:
        """How many facts of each relation have the entity as subject, and as object."""
        if row not in self._relations:
            kg, out = self.kg, []
            for rel, off in ((kg.fact_rel, kg.fact_off), (self.in_rel, self.in_off)):
                r, c = np.unique(rel[int(off[row]):int(off[row + 1])], return_counts=True)
                out.append({int(x): int(y) for x, y in zip(r, c)})
            self._relations[row] = tuple(out)
        return self._relations[row]

    def others(self, row: int, code: int, incoming: bool) -> list[int]:
        """The entities on the other end of the facts of one relation."""
        rel, off, end = (self.in_rel, self.in_off, self.in_sub) if incoming else \
            (self.kg.fact_rel, self.kg.fact_off, self.kg.fact_obj)
        a, b = int(off[row]), int(off[row + 1])
        return [int(x) for x in end[a:b][rel[a:b] == code][:OF_RELATION]]


class HostView:
    """The KB one question sees, behind the interface of the methods' own client (query_all). added: the missing facts, in
    the filled condition. Every function returns what the methods' own server returns, with our KB behind it."""

    def __init__(self, kb: HostKB, q: dict | None = None, filled: bool = False, pages=None):
        self.kb, self.kg, self.pages = kb, kb.kg, pages
        self.names: dict[str, str] = {}              # entities only the added facts know: id -> name
        self.new_rel: dict[str, str] = {}            # relations only the added facts have: pid -> label
        self.links: dict[tuple, str] = {}            # (subject id, pid, object id) -> the object as 2f shows it
        self.values: list[tuple] = []                # (subject id, pid, value)
        self.alias: dict[str, set] = defaultdict(set)
        self.read: list[tuple] = []                  # (entity id, pid) whose facts the method listed, in order
        if q and filled:
            self._add(q)

    def _add(self, q):
        for f, i in zip(q["added"], {"NA": [0], "NB": [1], "NN": [0, 1]}[q["cat"]]):
            if f["relation"] in self.kg.rel_code:
                pid = self.kb.pids[self.kg.rel_code[f["relation"]]]
            else:
                pid = next((p for p, r in self.new_rel.items() if r == f["relation"]),
                           DATE_PIDS.get(f["relation"], f"P{900001 + i}"))
                self.new_rel[pid] = f["relation"]
            self._entity(f["id"], f["title"], f["names"])
            other = (q["d"] if i == 0 else q["y"])["id"]
            if other is None:
                self.values.append((f["id"], pid, f["object"]))
            else:
                self._entity(other, f["object"], [])
                self.links[f["id"], pid, other] = f["object"]

    def _entity(self, qid, title, names):
        if self.kg.row(qid) < 0:
            self.names.setdefault(qid, title)
            self.alias[qid] |= {loose(n) for n in [title, *names]}

    # ---- the functions of the methods' client
    def query_all(self, method, *args):
        return getattr(self, "_" + method)(*args)

    def label(self, qid: str) -> str:
        row = self.kg.row(qid)
        return self.kg.title(row) if row >= 0 else self.names.get(qid, "")

    def _ids(self, rows) -> list[str]:
        rows = sorted(dict.fromkeys(rows), key=lambda r: (-sum(self.kb.degree(r)), r))[:SAME_NAME]
        return [self.kg.id(r) for r in rows]

    def _label2qid(self, label):
        """Entities whose title is this name, up to what stands in parentheses when the name has none (a Wikidata label has
        none either)."""
        name, kg = str(label).strip(), self.kg
        rows = [r for r in kg.named("n", key(name)) if key(kg.title(r)) == key(name)]
        if strip_paren(name) == name and loose(name):
            rows += kg.named("b", loose(name))
        return self._ids(rows) + [q for q, n in self.alias.items() if loose(name) in n]

    def _alias2qids(self, alias):
        """Entities that have this name among their names."""
        name, kg = str(alias).strip(), self.kg
        return self._ids(kg.named("n", key(name)) + (kg.named("l", loose(name)) if loose(name) else []))

    def _find_similar_entities(self, name, k=5, nprobe=64):
        """When no name fits: the entities with the same name before the parentheses, then titles spelled almost alike. (The
        methods' own server looks among embedded labels.)"""
        kg, want = self.kg, loose(str(name))
        how, rows = kg.find(str(name))
        close = {loose(kg.title(r)): [r] for r in rows[:SAME_NAME]} if how == "near" else {}
        for t in kg.close_names(str(name), k):
            close.setdefault(loose(t), kg.named("n", key(t)))
        out = [{"label": t, "qids": self._ids(r), "score": difflib.SequenceMatcher(None, want, t).ratio()}
               for t, r in close.items()]
        return sorted(out, key=lambda x: -x["score"])[:k]

    def _qid2label(self, qid):
        return [self.label(qid)] if self.label(qid) else []

    def _qid2aliases(self, qid):
        return []                    # the KB leads from a name to its entity, not back

    def _qid2description(self, qid):
        return []                    # Wikidata5M has none; the titles say "(1917 film)" where names repeat

    def _get_label_degree(self, qid):
        row = self.kg.row(qid)
        i, o = self.kb.degree(row) if row >= 0 else (0, 0)
        return {"in": i + sum(x[2] == qid for x in self.links), "out": o + sum(x[0] == qid for x in self.links),
                "attr": sum(x[0] == qid for x in self.values)}

    def _rel(self, pid):
        return self.new_rel[pid] if pid in self.new_rel else self.kg.relations[self.kb.code[pid]]

    def _get_all_relations_of_an_entity(self, qid):
        row, out = self.kg.row(qid), {}
        for side, end, k in (("head", 0, 0), ("tail", 2, 1)):
            n = Counter({self.kb.pids[c]: x for c, x in self.kb.relations(row)[k].items()}) if row >= 0 else Counter()
            n.update(x[1] for x in self.links if x[end] == qid)
            if side == "head":
                n.update(x[1] for x in self.values if x[0] == qid)
            out[side] = [{"pid": p, "label": self._rel(p), "counter": x} for p, x in n.items()]
        return out

    def _get_tail_entities_given_head_and_relation(self, qid, pid):
        """head: the subjects of the relation's facts about the entity; tail: their objects."""
        row, out = self.kg.row(qid), {}
        for side, mine, other, incoming in (("head", 2, 0, True), ("tail", 0, 2, False)):
            ids = [x[other] for x in self.links if x[mine] == qid and x[1] == pid]
            if row >= 0 and pid in self.kb.code:
                ids += [self.kg.id(r) for r in self.kb.others(row, self.kb.code[pid], incoming)]
            out[side] = [{"qid": i, "label": self.links.get((qid, pid, i)) or self.label(i)} for i in dict.fromkeys(ids)]
        return out

    def _get_tail_values_given_head_and_relation(self, qid, pid):
        return list(dict.fromkeys(v for s, p, v in self.values if s == qid and p == pid))

    def _label2pid(self, label):
        """ToG-2 asks for relations in lower case."""
        want = str(label).lower()
        return [p for p, r in self.new_rel.items() if r.lower() == want] or \
            [self.kb.pids[c] for r, c in self.kg.rel_code.items() if r.lower() == want]

    # ---- ToG-2 reads pages through the same client
    def get_wikipedia_page(self, entity, section=None):
        pid = self.pages.of_entity(entity["id"], entity["name"])
        # an entity whose page is not among the passages stays a candidate (ToG-2 drops entities without a page)
        return entity["name"] if pid is None else self.pages.page(pid).summary

    def test_connections(self):
        pass


# ---- the text
class Page:
    """What the methods read of a Wikipedia page. The passages are paragraphs: the page has its text and no sections."""
    sections = ()

    def __init__(self, pid, title, text):
        self.pid, self.title, self.summary, self.fullurl = pid, title, text, f"passage:{pid}"


class Pages:
    """The passages as pages, one per title. Another name of an entity leads to its page, as a redirect of Wikipedia does:
    the names are those of the KB, whose titles are of another year than the passages'."""

    def __init__(self, docs, search, kg):
        self.docs, self.search, self.kg = docs, search, kg
        self.same, self.lower, self.plain, self.base, self.of_row = {}, {}, {}, defaultdict(list), {}
        other = {}                                       # entities reached only by another name than their title
        for d in docs:
            t, pid = d["title"], d["id"]
            self.same[t] = pid
            self.lower.setdefault(key(t), pid)
            self.plain.setdefault(loose(t), pid)
            if strip_paren(t) != t:
                self.base[loose(strip_paren(t))].append(pid)
            rows = kg.named("n", key(t))
            own = [r for r in rows if kg.title(r) == t]
            if own:
                self.of_row[own[0]] = pid
            elif len(rows) == 1:
                other.setdefault(rows[0], pid)
        self.of_row = {**other, **self.of_row}
        self.plain.pop("", None)

    def page(self, pid: int) -> Page:
        d = self.docs[pid]
        return Page(pid, d["title"], d["text"])

    def titled(self, name) -> int | None:
        """The page with this title; case, accents and punctuation aside."""
        name = str(name).strip()
        for where, k in ((self.same, name), (self.lower, key(name)), (self.plain, loose(name))):
            if k in where:
                return where[k]
        return None

    def of_entity(self, qid: str, name: str) -> int | None:
        row = self.kg.row(qid) if re.fullmatch(r"Q\d+", str(qid)) else -1
        return self.of_row[row] if row in self.of_row else self.titled(name)

    def query(self, name, lang="en", retries=3, backoff_factor=1):
        """Stands for query_wikipedia_api of Cognition on Graph: the page of that title or name; the choice between the pages
        that share the name, as a disambiguation page gives it; or the titles a search finds."""
        name = str(name).strip()
        pid = self.titled(name)
        if pid is None:
            how, rows = self.kg.find(name)
            pids = list(dict.fromkeys([*self.base.get(loose(name), []),
                                       *(self.of_row[r] for r in rows if how == "exact" and r in self.of_row)]))
            if len(pids) > 1:
                return "DISAMBIGUATION", [self.docs[i]["title"] for i in pids]
            pid = pids[0] if pids else None
        if pid is not None:
            return "SUCCESS", self.page(pid)
        found = self.search.search(name, k=10) if name else []
        return "NOT_FOUND", None, list(dict.fromkeys(d["title"] for d in found))


def sentences(text: str) -> list[tuple[int, int]]:
    """Offsets of the sentences of a text, by the library that ToG-2 uses. (A rule of our own cut names like "W. Duncan
    Mansfield" in two: 2.5% of the facts then stood in no sentence.)"""
    from blingfire import text_to_sentences_and_offsets
    return [tuple(x) for x in text_to_sentences_and_offsets(text)[1]] if text.strip() else []


# ---- the encoder
class Embedder:
    """BAAI/bge-m3 as the methods use it (first token, normalized). The texts of all threads are encoded together."""
    model_name = "BAAI/bge-m3"
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    files = ["config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "sentencepiece.bpe.model"]              # all it needs; scripts/get_hosts.py fetches these and no other file
    # the example of its model card, with the similarities its authors publish: a model that was loaded wrongly shows here
    CARD = (["What is BGE M3?", "Defination of BM25"],
            ["BGE M3 is an embedding model supporting dense retrieval, lexical matching and multi-vector interaction.",
             "BM25 is a bag-of-words retrieval function that ranks a set of documents based on the query terms appearing in each "
             "document"], [[0.6265, 0.3477], [0.3499, 0.678]])

    def __init__(self, mock=False, max_length=512, max_batch=128):
        self.max_length, self.max_batch, self.model = max_length, max_batch, None
        if mock:
            from .dense import HashEncoder
            self.mock = HashEncoder()
        else:
            import torch
            from transformers import AutoModel, AutoTokenizer
            folder = self.folder()
            self.torch, self.tok = torch, AutoTokenizer.from_pretrained(folder)
            self.model = AutoModel.from_pretrained(folder).float().eval()
            self.device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 3 * 2 ** 30 else "cpu"
            try:
                self.model.to(self.device)
                if self.device == "cuda":
                    self.model.half()
            except RuntimeError as e:
                self._cpu(e)
            off = float(np.abs(self._run(self.CARD[0]) @ self._run(self.CARD[1]).T - np.array(self.CARD[2])).max())
            if off > 0.02:
                raise SystemExit(f"[hosts] {self.model_name} does not give the numbers of its model card (off by {off:.3f})")
            print(f"[hosts] {self.model_name} on {self.device}; its model card's example is met within {off:.4f}", flush=True)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    @classmethod
    def folder(cls) -> str:
        """Where the files are. (Asked file by file: snapshot_download(local_files_only=True) refuses a folder that lacks any
        file of the repository, also one that nobody asked for.)"""
        from huggingface_hub import try_to_load_from_cache
        at = [try_to_load_from_cache(cls.model_name, f, revision=cls.revision) for f in cls.files]
        lacks = [f for f, x in zip(cls.files, at) if not isinstance(x, str)]
        if lacks:
            raise SystemExit(f"[hosts] {cls.model_name}: {', '.join(lacks)} not downloaded; run scripts/get_hosts.py")
        return os.path.dirname(at[0])

    def _cpu(self, why):
        print(f"[hosts] the encoder goes to the cpu ({str(why)[:80]})", flush=True)
        self.device = "cpu"
        self.model.float().to("cpu")

    def _run(self, texts):
        if self.model is None:
            return self.mock.encode(texts)
        torch = self.torch
        with torch.no_grad():
            x = self.tok(texts, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt").to(self.device)
            e = torch.nn.functional.normalize(self.model(**x).last_hidden_state[:, 0].float(), dim=-1)
        return e.cpu().numpy()

    def _loop(self):
        while True:
            batch = [self.q.get()]
            until = time.time() + 0.003
            while sum(len(b[0]) for b in batch) < self.max_batch:
                try:
                    batch.append(self.q.get(timeout=max(0.0, until - time.time())))
                except queue.Empty:
                    break
            texts = [t for b in batch for t in b[0]]
            try:
                order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
                out = [None] * len(texts)
                for a in range(0, len(order), self.max_batch):
                    part = order[a:a + self.max_batch]
                    try:
                        vecs = self._run([texts[i] for i in part])
                    except RuntimeError as e:            # the GPU has no room any more
                        if self.model is None or self.device == "cpu":
                            raise
                        self._cpu(e)
                        vecs = self._run([texts[i] for i in part])
                    for i, v in zip(part, vecs):
                        out[i] = v
                a = 0
                for t, box, ready in batch:
                    box.append(out[a:a + len(t)])
                    a += len(t)
                    ready.set()
            except Exception as e:
                for _, box, ready in batch:
                    box.append(e)
                    ready.set()

    def encode(self, texts) -> np.ndarray:
        texts = [str(t).replace("\n", " ") for t in texts]
        box, ready = [], threading.Event()
        self.q.put((texts, box, ready))
        ready.wait()
        if isinstance(box[0], Exception):
            raise box[0]
        return np.stack(box[0])

    # the names the two methods call
    def embed_query(self, text):
        return self.encode([text])[0]

    def embed_documents(self, texts):
        return self.encode(texts)
    encode_queries = encode_passages = encode


# ---- the model
class Talk:
    """The model as the methods call it. One question runs in one thread; what it asked is counted there."""

    def __init__(self, model, base_url):
        from openai import OpenAI
        self.model, self.here = model, threading.local()
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600, max_retries=0)

    def alive(self) -> bool:
        try:
            self.c.models.list(timeout=20)
            return True
        except Exception:
            return False

    def start(self, watch):
        self.here.ep = dict(calls=0, again=0, too_long=0, cut=0, prompt_tokens=0, completion_tokens=0, saw=[None, None],
                            asked=Counter(), watch=watch)
        return self.here.ep

    def ask(self, messages, max_tokens=None, n=1, **more):
        """(answer, error). error: the prompt does not fit into the model's context."""
        from openai import BadRequestError
        ep, text = self.here.ep, "\n".join(m["content"] for m in messages)
        flat = " ".join(text.split())
        for i, wanted in enumerate(ep["watch"]):
            if ep["saw"][i] is None and any(s in flat for s in wanted):
                ep["saw"][i] = ep["calls"]
        k = ep["asked"][text]
        ep["asked"][text] += 1
        how = dict(temperature=0.0) if k == 0 else dict(temperature=0.7, top_p=0.8, seed=k)
        ep["again"] += k > 0
        last = "the prompt does not fit"
        for limit in dict.fromkeys(min(m, max_tokens or m) for m in MAX_NEW):
            for i in range(6):
                try:
                    r = self.c.chat.completions.create(
                        model=self.model, messages=messages, max_tokens=limit, **how, **more,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                    break
                except BadRequestError as e:
                    last, r = str(e)[:300], None
                    if not any(x in last.lower() for x in TOO_LONG):
                        raise ServerDown(last) from e         # a request the server refuses for another reason is our mistake
                    break
                except Exception as e:
                    if i == 5:
                        raise ServerDown(f"{type(e).__name__}: {str(e)[:200]}") from e
                    time.sleep(2 * 2 ** i)
            if r is not None:
                ep["calls"] += 1
                if r.usage:
                    ep["prompt_tokens"] += r.usage.prompt_tokens or 0
                    ep["completion_tokens"] += r.usage.completion_tokens or 0
                ep["cut"] += r.choices[0].finish_reason == "length"
                out = r.choices[0].message.content or ""
                return out.split("</think>")[-1].strip() if "</think>" in out else out, None
        ep["too_long"] += 1
        return "", last


# ---- the methods' code
class _Offline(types.ModuleType):
    """Stands for a library that the methods import only for what is replaced here. Using anything else of it is an error,
    so nothing can reach the network unnoticed."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def refuse(*a, **k):
            raise RuntimeError(f"{self.__name__}.{name} was called: the methods must not reach outside this environment")
        return refuse


def _import(folder: str, names: list[str]) -> list:
    """Import modules of the released code from its folder, with stand-ins for libraries they do not need here."""
    stand = {}
    for name in ("langchain_huggingface", "langchain", "langchain.text_splitter", "langchain_core", "langchain_core.vectorstores",
                 "sentence_transformers", "dotenv", "wikipediaapi", "wikipedia", "requests", "bs4", "pandas", "psutil",
                 "FlagEmbedding"):
        stand[name] = _Offline(name)
    stand["langchain_huggingface"].HuggingFaceEmbeddings = type("HuggingFaceEmbeddings", (), {})
    stand["langchain.text_splitter"].RecursiveCharacterTextSplitter = stand["langchain"].no_sections
    stand["langchain_core.vectorstores"].InMemoryVectorStore = stand["langchain_core"].no_sections
    stand["dotenv"].load_dotenv = lambda *a, **k: False
    stand["bs4"].BeautifulSoup = stand["bs4"].parse
    stand["wikipedia"].wikipedia = types.SimpleNamespace(API_URL="")
    stand["wikipedia"].set_user_agent = lambda *a, **k: None
    stand["ujson"] = json
    # both methods call their files main, utils, client, ...: neither may find the other's, or anything of this name elsewhere
    theirs = {os.path.splitext(x)[0] for x in os.listdir(folder)}
    mine = lambda n: n.split(".")[0] in theirs and n != "__main__"
    before = {n: m for n, m in sys.modules.items() if n in stand or mine(n)}
    for n in before:
        del sys.modules[n]
    sys.modules.update(stand)
    sys.path.insert(0, folder)
    importlib.invalidate_caches()
    try:
        out = [importlib.import_module(n) for n in names]
        loaded = {n: m for n, m in sys.modules.items() if mine(n)}
    finally:
        sys.path.remove(folder)
        for n in [n for n in sys.modules if n in stand or mine(n)]:
            del sys.modules[n]
        sys.modules.update(before)
    real = os.path.realpath(folder)
    for n, m in loaded.items():
        where = getattr(m, "__file__", None) or next(iter(m.__path__))       # a folder without __init__.py has no file
        if not os.path.realpath(where).startswith(real + os.sep):
            raise SystemExit(f"[hosts] {n} was imported from {where}, not from {folder}")
        m.print = lambda *a, **k: None                   # their code reports every step on the screen and waits after errors
        if getattr(m, "time", None) is time:
            m.time = types.SimpleNamespace(sleep=lambda s: None, time=time.time, perf_counter=time.perf_counter)
    return out


class Cog:
    """One question for Cognition on Graph. The settings are those of its released 2WikiMultiHopQA run, but for the number
    of facts listed at once (400, not 1200: the context here is 16,384 tokens)."""
    ARGS = dict(max_length=None, max_length_entity_link=None, max_length_plan=None, max_length_relation_discovery=None,
                max_display_facts=400, fact_pruning_retries=5, kg_prune_method="filter", kg_verbose_report=False,
                wiki_verbose_report=False, plan_retries=5, kg_top_k=20, entity_link_method="analysis",
                entity_link_context="question_query", enable_thinking=False, max_turns=4, skip_tier1_fallback=False,
                wikipedia_method="with_tables", synthesis_method="extract_and_judgment", max_page_retrieval_interactions=6,
                section_chunks=3, use_indent=True, embedding_model=Embedder.model_name, base_url="", model="")
    ENDS = {"COMPLETED_SUCCESSFULLY": "answer", "COMPLETED_BY_MAX_TURNS": "budget"}        # anything else: a step failed

    def __init__(self, root, talk: Talk, emb: Embedder, pages: Pages):
        folder = os.path.join(root, "CoG")
        self.main, self.utils, self.plan, self.api, self.table, self.flow = _import(
            folder, ["main", "utils", "plan.workflow", "wiki.api", "wiki.workflow_table", "kg.workflow"])
        self.emb, self.args = emb, argparse.Namespace(**self.ARGS)

        def run_llm(prompt, args, module="main", n=1, max_tokens=None, **k):
            if n != 1 or k:
                raise ServerDown(f"a call this version does not know: n={n}, {k}")
            return talk.ask([{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": prompt}],
                            max_tokens)
        self.utils.run_llm = self.plan.run_llm = run_llm
        self.api.query_wikipedia_api = pages.query
        self.table.get_wikipedia_tables = lambda url, *a, **k: ("SUCCESS", [])
        listed = self.flow.run_kg_filter

        def run_kg_filter(*a, **k):                       # note which facts it lists, then do what it does
            k["client"].read.append((k["linked_entity"]["qid"], list(k["discovery_result"].get("selected_pids", []))))
            return listed(*a, **k)
        self.flow.run_kg_filter = run_kg_filter

    def answer(self, q, view):
        out, turns, *_, pages = self.main.run_full_workflow(q["question"], copy.copy(self.args), view, self.emb)
        how, text = out["reasoning_type"], str(out["final_answer"] or "")
        if str(how).startswith("FALLBACK"):               # its last resort answers from memory: "... The answer is {X}."
            text = braces(text)
        return text, self.ENDS.get(how, "format"), dict(ended=how, turns=len(turns), pages=sorted(map(str, pages)))


class Tog2:
    """One question for ToG-2, with the settings the released version starts with."""
    ARGS = dict(dataset="", width=3, depth=3, remove_unnecessary_rel=True, api_key="EMPTY", base_url="", model="",
                relation_prune_model="", embedding_model="bge-m3", relation_prune=True, relation_prune_combination=True,
                num_sents_for_reasoning=10, topic_prune=True, gpt_only=None, self_consistency=False,
                self_consistency_threshold=-1, clue_query=True, sliding_window=(1, 1), max_length=None,
                temperature_exploration=0, temperature_reasoning=0)

    def __init__(self, root, talk: Talk, emb: Embedder, pages: Pages):
        folder = os.path.join(root, "baseline", "ToG-2")
        self.main, self.utils, self.func, self.search = _import(folder, ["main", "utils", "wiki_func", "search"])
        self.emb, self.args = emb, argparse.Namespace(**self.ARGS)

        def run_llm(prompt, temperature, max_tokens, api_key, engine, n=1, enable_thinking=False, base_url=None):
            if n != 1:
                raise ServerDown(f"a call this version does not know: n={n}")
            return talk.ask([{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": prompt}],
                            max_tokens)[0]
        for m in (self.main, self.utils, self.func):
            m.run_llm = run_llm
        self.func.run_llm_json = None                     # only for three and more start entities; there is one
        self.search.split_paragraphs = lambda text: [text.strip()] if text.strip() else []     # a page is one paragraph
        self.search.quiet_model_call = lambda f, *a, **k: f(*a, **k)       # (theirs moves stderr, which threads share)
        # of 50 and more entities it takes 50 at random; here always the same ones
        self.func.random = types.SimpleNamespace(sample=lambda xs, n: sorted(xs, key=lambda x: zlib.crc32(x["id"].encode()))[:n])

    def answer(self, q, view):
        x = q["x"]
        text, walked, *_, end, remark = self.main.main_wiki_new(
            q["question"], {x["id"]: view.label(x["id"]) or x["title"]}, "", {}, copy.copy(self.args), self.emb, view)
        view.read = [(r["entity_id"], [r["relation"]]) for step in walked for r in step["current_entity_relations_list"]]
        return braces(str(text or "")), "answer" if end == "reasoning stop" else "budget", dict(ended=str(remark)[:60])


def braces(text: str) -> str:
    """Both methods put the answer in curly brackets: "{Yes}. ... the answer is {Paris}"."""
    found = [x.strip() for x in re.findall(r"\{(.*?)\}", text, re.S)]
    left = [x for x in found if x.lower() not in ("yes", "no", "")]
    if left:
        return left[0]
    m = re.search(r"answer is:?\s*(.+)", text, re.I | re.S)
    return (m.group(1) if m else text).strip()


METHODS = {"cog": Cog, "tog2": Tog2}


def episode(method, talk: Talk, kb: HostKB, pages: Pages, q: dict, cond: str) -> dict:
    """The record of one question, in the form of the other conditions."""
    view = HostView(kb, q, CONDITIONS[cond][1], pages)
    watch = []
    for pid, _, value in facts_of(q):
        d = pages.docs[pid]
        watch.append([" ".join(d["text"][a:b].split()) for a, b in sentences(d["text"]) if any(v in key(d["text"][a:b]) for v in value)])
    ep, error = talk.start(watch), None
    try:
        pred, finish, more = method.answer(q, view)
    except Exception as e:                               # their code stopped: the question has no answer
        pred, finish, more = "unknown", "format", dict(ended="error")
        tb = e.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        error = f"{type(e).__name__}: {str(e)[:200]} ({os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno})"
    pred = " ".join(pred.split())[:500] or "unknown"
    return {"qid": q["qid"], "cond": cond, "cat": q["cat"], "prediction": pred, "finish": finish, "unknown": is_unknown(pred),
            "rule": not is_unknown(pred) and same_answer_by_rule(pred, q["golds"]), "turns": ep["calls"], "steps": [],
            "calls": {}, "lookups": [], "queries": [], "repeats": 0, "saw": ep["saw"], "format_errors": ep["again"], "unclosed": 0,
            "messages": [], "host": dict(more, listed=view.read, error=error, too_long=ep["too_long"], cut=ep["cut"],
                                         prompt_tokens=ep["prompt_tokens"], completion_tokens=ep["completion_tokens"])}
