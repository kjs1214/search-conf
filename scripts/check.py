"""Checks of the conversations before any model runs (CPU, a second)."""
from sconf import cells as C

docs = [{"title": "T1", "text": "aaa"}, {"title": "T2", "text": "bbb"}]
M = {(w, k, p): C.messages(w, k, p, "Q?", "the query", [] if k in ("empty", "none") else docs, "CAND")
     for w, k in C.CELLS for p in C.PROBES}
assert len(C.CELLS) == 9 and len(M) == 36
for (w, k, p), m in M.items():
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[-1]["content"].endswith(C.PROBES[p].format(cand="CAND")), "same probe at the end"
    assert m[:2] == M[("none", "none", p)][:2], "same opening"
for k in ("real", "off", "empty"):
    for p in C.PROBES:
        o, t = M[("own", k, p)], M[("other", k, p)]
        s = "<search>the query</search>"
        assert o[2]["content"] == s and t[2]["content"] == C.ACK
        assert t[3]["content"] == s + "\n" + o[3]["content"], "own and other differ only in who holds the search"
assert "earch" not in M[("given", "real", "ptrue")][3]["content"]
print("[check] conversations ok")
