"""Dense passage search as in Search-R1: E5 query encoder + a FAISS flat index over wiki-18.

The agent calls search() from many worker threads. A single background thread collects the
pending queries into batches, so the index is scanned once per batch instead of once per query
(a flat index over ~21M passages costs about the same for 1 query as for 32).
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np


class E5Encoder:
    def __init__(self, model: str = "intfloat/e5-base-v2", device: str | None = None, max_length: int = 256):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).eval()
        self.max_length = max_length
        want = device
        if want is None:                            # GPU only if there is clearly room next to the LLM server
            want = "cpu"
            if torch.cuda.is_available():
                try:
                    free, _ = torch.cuda.mem_get_info()
                    want = "cuda" if free > 4 * 2 ** 30 else "cpu"
                except Exception:
                    want = "cpu"
        try:
            self.model.to(want)
            if want == "cuda":
                self.model.half()
            self.device = want
        except Exception as e:
            print(f"[retriever] encoder on {want} failed ({type(e).__name__}); using cpu", flush=True)
            self._to_cpu()
        print(f"[retriever] query encoder {model} on {self.device}", flush=True)

    def _to_cpu(self):
        self.model.float().to("cpu")
        self.device = "cpu"

    def encode(self, queries: list[str]) -> np.ndarray:
        return self._safely([f"query: {q}" for q in queries], self.max_length)

    def encode_page(self, title: str, text: str) -> np.ndarray:
        """One page the way scripts/build_e5_index.py encodes the passages of the index."""
        return self._safely([f'passage: "{title}"\n{text}'], 512)[0]

    def _safely(self, texts: list[str], max_length: int) -> np.ndarray:
        try:
            return self._encode(texts, max_length)
        except RuntimeError as e:                   # GPU memory taken by the LLM server meanwhile
            if self.device == "cpu":
                raise
            print(f"[retriever] encoding on gpu failed ({str(e)[:80]}); switching to cpu", flush=True)
            self._to_cpu()
            return self._encode(texts, max_length)

    def _encode(self, texts: list[str], max_length: int) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = self.tok(texts, max_length=max_length, padding=True, truncation=True, return_tensors="pt").to(self.device)
            h = self.model(**x).last_hidden_state
            m = x["attention_mask"][..., None].bool()
            e = h.masked_fill(~m, 0.0).sum(1) / x["attention_mask"].sum(1)[..., None]
            e = torch.nn.functional.normalize(e.float(), dim=-1)
        return e.cpu().numpy().astype(np.float32, order="C")


class HashEncoder:
    """Bag-of-words hashing 'encoder' for tests: lets the whole dense path (index, server, client)
    run without a model. Never used for experiments."""
    DIM = 256

    def __init__(self):
        import re
        self._tok = re.compile(r"\w+")

    def encode(self, texts: list[str]) -> np.ndarray:
        import zlib
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in self._tok.findall(t.lower()):
                out[i, zlib.crc32(w.encode()) % self.DIM] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    def encode_page(self, title: str, text: str) -> np.ndarray:
        return self.encode([f"{title} " * 4 + " ".join(text.split()[:20])])[0]


def filtered_search(top_ids, docs, query: str, k: int, exclude, max_n: int) -> list[dict]:
    """Top k passages that are not excluded; looks deeper when many of the best ones are blocked."""
    if not query or not query.strip():
        return []
    n = min(k + len(exclude) + 5, 1024)
    while True:
        ids = top_ids(query, n)
        out = [i for i in ids if i not in exclude][:k]
        if len(out) >= k or n >= max_n or len(ids) < n:
            return [docs[i] for i in out]
        n = min(n * 4, max_n)


class RemoteDenseSearch:
    """Client of scripts/retriever_server.py. The index (65 GB for wiki-18) is loaded once by the
    server and shared by every run of the job; passages are read locally from the corpus file."""
    MAX_N = 16384

    def __init__(self, docs, url: str, timeout: float = 600.0):
        self.docs, self.url, self.timeout = docs, url.rstrip("/"), timeout
        info = self._get("/health")
        if info.get("ntotal") != len(docs):
            raise ValueError(f"server index has {info.get('ntotal')} vectors, corpus has {len(docs)} passages")

    def _get(self, path: str) -> dict:
        import json
        import urllib.request
        with urllib.request.urlopen(self.url + path, timeout=self.timeout) as r:
            return json.load(r)

    def _ask(self, what: dict) -> dict:
        import json
        import urllib.request
        req = urllib.request.Request(self.url + "/search", data=json.dumps(what).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))

    def top_ids(self, query: str, n: int) -> list[int]:
        return self._ask({"query": query, "n": int(n)})["ids"]

    def top_with(self, query: str, n: int, title: str, text: str) -> tuple[list[int], list[float], float]:
        """The first n passages, their scores, and the score that one more page would have."""
        r = self._ask({"query": query, "n": int(n), "page": {"title": title, "text": text}})
        return r["ids"], r["scores"], r["page_score"]

    def search(self, query: str, k: int = 3, exclude=frozenset()) -> list[dict]:
        return filtered_search(self.top_ids, self.docs, query, k, exclude, self.MAX_N)

    def stats(self) -> str:
        return self._get("/health").get("stats", "")


class _Pending:
    __slots__ = ("query", "n", "event", "ids", "scores", "vector", "error")

    def __init__(self, query: str, n: int):
        self.query, self.n = query, n
        self.event = threading.Event()
        self.ids, self.scores, self.vector, self.error = None, None, None, None


class DenseSearch:
    MAX_N = 16384

    def __init__(self, docs, index=None, index_path: str | None = None, encoder=None,
                 model: str = "intfloat/e5-base-v2", device: str | None = None,
                 max_batch: int = 64, wait_ms: float = 15.0):
        self.docs = docs
        if index is None:
            import faiss
            t0 = time.time()
            print(f"[retriever] loading index {index_path} ...", flush=True)
            index = faiss.read_index(index_path)
            print(f"[retriever] index loaded: {index.ntotal:,} vectors in {time.time() - t0:.0f}s", flush=True)
        self.index = index
        if index.ntotal != len(docs):
            raise ValueError(f"index has {index.ntotal} vectors but the corpus has {len(docs)} passages")
        self.encoder = encoder or E5Encoder(model, device)
        self.max_batch, self.wait = max_batch, wait_ms / 1000.0
        self.n_queries = self.n_batches = 0
        self.busy = 0.0
        self.known: dict[tuple, list[int]] = {}         # the same query is asked again by other conditions and models
        self.scored: dict[tuple, tuple] = {}            # the same with the scores and the query's vector (top_with)
        self.pages: dict[tuple, np.ndarray] = {}        # vectors of the pages given to top_with
        self.page_lock = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            batch = [self._q.get()]
            deadline = time.time() + self.wait
            while len(batch) < self.max_batch:
                left = deadline - time.time()
                if left <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=left))
                except queue.Empty:
                    break
            t0 = time.time()
            try:
                emb = self.encoder.encode([p.query for p in batch])
                n = max(p.n for p in batch)
                scores, ids = self.index.search(emb, n)
                for p, row, score, vector in zip(batch, ids, scores, emb):
                    p.ids = [int(i) for i in row[:p.n] if i >= 0]
                    p.scores, p.vector = [float(x) for x in score[:len(p.ids)]], vector
            except Exception as e:                  # hand the error to the callers, keep serving
                for p in batch:
                    p.error = e
            self.n_queries += len(batch)
            self.n_batches += 1
            self.busy += time.time() - t0
            for p in batch:
                p.event.set()

    def _run(self, query: str, n: int) -> _Pending:
        p = _Pending(query, n)
        self._q.put(p)
        p.event.wait()
        if p.error is not None:
            raise p.error
        return p

    def _top(self, query: str, n: int) -> list[int]:
        return self._run(query, n).ids

    def top_ids(self, query: str, n: int) -> list[int]:
        n = min(int(n), self.MAX_N)
        if (query, n) in self.known:
            return self.known[query, n]
        return self.known.setdefault((query, n), self._top(query, n))

    def top_with(self, query: str, n: int, title: str, text: str) -> tuple[list[int], list[float], float]:
        """The first n passages, their scores, and the score that one more page would have: the same encoder, the same product."""
        n = min(int(n), self.MAX_N)
        if (query, n) not in self.scored:
            p = self._run(query, n)
            self.scored[query, n] = (p.ids, p.scores, p.vector)
        ids, scores, vector = self.scored[query, n]
        with self.page_lock:
            if (title, text) not in self.pages:
                self.pages[title, text] = self.encoder.encode_page(title, text)
        return ids, scores, float(self.pages[title, text] @ vector)

    def search(self, query: str, k: int = 3, exclude=frozenset()) -> list[dict]:
        return filtered_search(self.top_ids, self.docs, query, k, exclude, self.MAX_N)

    def stats(self) -> str:
        if not self.n_batches:
            return "no queries yet"
        return (f"{self.n_queries} queries in {self.n_batches} batches "
                f"({self.n_queries / self.n_batches:.1f} per batch), "
                f"{1000 * self.busy / self.n_queries:.0f} ms per query")
