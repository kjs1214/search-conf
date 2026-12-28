"""Client of an OpenAI-compatible server: greedy unless told otherwise, thinking off."""
import time

from openai import BadRequestError, OpenAI

from .errors import ContextOverflow

_TOO_LONG = ("maximum context length", "context length", "too many tokens", "too long", "max_tokens",
             "maximum input length")


class LLM:
    def __init__(self, model, base_url, max_tokens=768):
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=300, max_retries=0)
        self.model, self.max_tokens = model, max_tokens

    def chat(self, messages, max_tokens=None, temperature=0.0, seed=None) -> str:
        for i in range(5):
            try:
                r = self.c.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens or self.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **({} if seed is None else {"seed": seed}))
                return r.choices[0].message.content or ""
            except BadRequestError as e:
                # a 400 is never fixed by asking again; a conversation that no longer fits ends the episode
                if any(m in str(e).lower() for m in _TOO_LONG):
                    raise ContextOverflow(str(e)[:300]) from e
                raise
            except Exception:
                if i == 4:
                    raise
                time.sleep(2 * 2 ** i)
