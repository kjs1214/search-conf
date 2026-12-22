"""Client of an OpenAI-compatible server: greedy, thinking off."""
import math
import time

from openai import BadRequestError, OpenAI


class LLM:
    def __init__(self, model, base_url):
        self.c, self.model = OpenAI(base_url=base_url, api_key="EMPTY", timeout=180, max_retries=0), model

    def _call(self, messages, max_tokens, **kw):
        for i in range(5):
            try:
                return self.c.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kw)
            except BadRequestError:
                raise
            except Exception:
                if i == 4:
                    raise
                time.sleep(2 * 2 ** i)

    def text(self, messages, max_tokens):
        return (self._call(messages, max_tokens).choices[0].message.content or "").strip()

    def first_token(self, messages, options):
        """{option: probability of a first token that reads as it}, summed over case and spaces."""
        ch = self._call(messages, 1, logprobs=True, top_logprobs=20).choices[0]
        out = dict.fromkeys(options, 0.0)
        for t in ch.logprobs.content[0].top_logprobs:
            k = t.token.strip().strip(".*\"'").lower()
            for o in options:
                if k == o.lower():
                    out[o] += math.exp(t.logprob)
        return out
