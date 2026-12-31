"""OpenAI-compatible Chat Completions for paraphrasing and factual equivalence."""

import hashlib
import json
import os

import httpx

from .prompts import (
    RELAXED_NLI_SCHEMA,
    RELAXED_NLI_SYSTEM_PROMPT,
    RELAXED_NLI_USER_TEMPLATE,
    clean_rewrite,
    rewrite_messages,
)

DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"


def _seed(*parts) -> int:
    payload = "\0".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _passes(raw: str) -> bool:
    try:
        value = json.loads(raw)
    except ValueError:
        return False
    if not isinstance(value, dict) or set(value) != set(RELAXED_NLI_SCHEMA["required"]):
        return False
    issues = value["issues"]
    return (
        value["source_facts_preserved"] == "yes"
        and value["candidate_facts_supported_by_source"] == "yes"
        and value["contradiction"] == "no"
        and value["fact_attributes_preserved"] == "yes"
        and isinstance(issues, list)
        and len(issues) <= 4
        and all(isinstance(s, str) and s.strip() and len(s) <= 160 for s in issues)
    )


class ChatAPI:
    """One thread-safe connection pool. A failed transport aborts the document."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        qwen: bool | None = None,
        timeout: float = 120,
        max_tokens: int = 64,
    ):
        if not model or not base_url or max_tokens <= 0:
            raise ValueError("base_url, model and a positive max_tokens are required")
        self.model = model
        self.qwen = "qwen" in model.lower() if qwen is None else qwen
        self.max_tokens = max_tokens
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
        )

    @classmethod
    def from_env(cls, **kwargs):
        return cls(
            base_url=os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1",
            model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL,
            api_key=os.getenv("OPENAI_API_KEY") if os.getenv("OPENAI_BASE_URL") else None,
            **kwargs,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._client.close()

    def _chat(self, messages, seed, *, judge=False) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "n": 1,
            "max_tokens": 256 if judge else self.max_tokens,
            "temperature": 0.0 if judge else 1.2,
            "top_p": 1.0 if judge else 0.99,
        }
        if self.qwen:
            body.update(seed=seed, top_k=0, chat_template_kwargs={"enable_thinking": False})
            if judge:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "equivalence", "schema": RELAXED_NLI_SCHEMA},
                }
        try:
            response = self._client.post("chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"chat request failed (HTTP {exc.response.status_code})") from None
        except httpx.HTTPError as exc:
            raise RuntimeError(f"chat request failed ({type(exc).__name__})") from None
        try:
            (choice,) = response.json()["choices"]
            if choice["finish_reason"] != "stop":
                return ""
            content = choice["message"]["content"]
            if isinstance(content, str):
                return content
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError("invalid Chat Completions response")

    def rewrite(self, source: str, ordinal: int) -> str:
        raw = self._chat(
            rewrite_messages(source, ordinal), _seed("final-set-clean", source, ordinal)
        )
        try:
            return clean_rewrite(raw)
        except ValueError:
            return ""

    def equivalent(self, source: str, candidate: str) -> bool:
        prompt = RELAXED_NLI_USER_TEMPLATE.format(source=source, candidate=candidate)
        if not self.qwen:
            prompt += "\nReturn JSON matching this schema:\n" + json.dumps(RELAXED_NLI_SCHEMA)
        messages = [
            {"role": "system", "content": RELAXED_NLI_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        seed = 1 + _seed("final-set-clean-nli", source, candidate) % (2**31 - 2)
        return _passes(self._chat(messages, seed, judge=True))
