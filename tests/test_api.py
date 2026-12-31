import json

import httpx
import pytest

from masc import ChatAPI
from masc.api import _passes
from masc.prompts import rewrite_messages

PASS = {
    "source_facts_preserved": "yes",
    "candidate_facts_supported_by_source": "yes",
    "contradiction": "no",
    "fact_attributes_preserved": "yes",
    "issues": [],
}


def test_distinct_prompts():
    assert len({rewrite_messages("One.", i)[1]["content"] for i in range(512)}) == 512


@pytest.mark.parametrize(
    "change",
    [
        {"source_facts_preserved": "uncertain"},
        {"fact_attributes_preserved": "no"},
        {"contradiction": "yes"},
        {"candidate_facts_supported_by_source": "no"},
        {"issues": [""]},
        {"extra": 123},
    ],
)
def test_fail_closed(change):
    assert _passes(json.dumps(PASS))
    assert not _passes(json.dumps(PASS | change))
    assert not _passes("No answer.")


def test_chat(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "api-token")
    monkeypatch.setenv("OPENAI_MODEL", "Qwen/test")
    monkeypatch.setenv("MASC_SECRET_KEY", "12345678912121212")
    replies = iter(
        [("length", "Truncated."), ("stop", 'Rewrite: "New."'), ("stop", json.dumps(PASS))]
    )

    def send(client, request, **kwargs):
        assert str(request.url) == "https://example.invalid/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer api-token"
        assert b"12345678912121212" not in request.content
        assert b"api-token" not in request.content
        body = json.loads(request.content)
        assert body["model"] == "Qwen/test" and body["n"] == 1
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        if body["temperature"] == 0:
            assert body["response_format"]["type"] == "json_schema"
        else:
            assert body["max_tokens"] == 64 and body["temperature"] == 1.2
        reason, text = next(replies)
        choice = {"message": {"content": text}, "finish_reason": reason}
        return httpx.Response(200, request=request, json={"choices": [choice]})

    monkeypatch.setattr(httpx.Client, "send", send)
    with ChatAPI.from_env() as api:
        assert api.rewrite("Source.", 0) == ""
        assert api.rewrite("Source.", 1) == "New."
        assert api.equivalent("Source.", "New.")


def test_generic_failure_hides_body(monkeypatch):
    def send(client, request, **kwargs):
        assert "chat_template_kwargs" not in json.loads(request.content)
        return httpx.Response(401, request=request, text="private error body")

    monkeypatch.setattr(httpx.Client, "send", send)
    with ChatAPI(base_url="https://example.invalid", model="custom") as api:
        with pytest.raises(RuntimeError, match="HTTP 401") as error:
            api.rewrite("Source.", 0)
        assert "private" not in str(error.value)
