"""Stand-in for the model server (pipeline check on a CPU; its numbers mean nothing)."""
import argparse, json, math, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--name"); A = ap.parse_args()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a): pass

    def out(self, o):
        b = json.dumps(o).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self): self.out({"object": "list", "data": [{"id": A.name, "object": "model"}]})

    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        m, last = r["messages"], r["messages"][-1]["content"]
        own = len(m) > 2 and "<search>" in m[2]["content"]
        p = 0.3 + 0.2 * own + 0.1 * (zlib.crc32(m[1]["content"].encode()) % 100) / 100     # own is +20 by construction
        lp = None
        if r.get("logprobs"):
            if "yes or no" in last: o = {"yes": p, " No": 1 - p}
            elif "A. search" in last: o = {"B": p, "A": 1 - p}
            else: o = {"A": p, "B": 1 - p}
            top = [{"token": k, "logprob": math.log(v), "bytes": None} for k, v in o.items()]
            t = max(o, key=o.get)
            lp = {"content": [{"token": t, "logprob": math.log(o[t]), "bytes": None, "top_logprobs": top}]}
        elif "0 to 100" in last: t = str(int(100 * p))
        elif "first search" in last: t = f"<search>{last.split(chr(10))[0][10:60]}</search>"
        else: t = "mock answer"
        self.out({"id": "x", "object": "chat.completion", "created": 0, "model": A.name, "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": t}, "logprobs": lp}]})


ThreadingHTTPServer(("0.0.0.0", A.port), H).serve_forever()
