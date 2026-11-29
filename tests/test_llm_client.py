"""Gemini client tests: retry rules, backoff, Retry-After, time budget, key safety. No network:
httpx.MockTransport answers every request, and sleep/random/clock are injected."""
import logging

import httpx
import pytest

from app.llm_client import Budget, GeminiClient, LLMError

KEY = "SECRET-KEY-123"
OK_BODY = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "{}"}]}}]}


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(responses, *, attempts=3, clock=None, rand=lambda: 1.0, **kw):
    """responses: list of httpx.Response or Exception, consumed one per request."""
    calls, sleeps = [], []
    queue = list(responses)

    def handler(request):
        calls.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    clock = clock or FakeClock()

    def sleep(s):
        sleeps.append(s)
        clock.t += s

    client = GeminiClient(KEY, "gemini-test", "https://llm.example", timeout=20, max_attempts=attempts,
                          http_client=httpx.Client(transport=httpx.MockTransport(handler)),
                          sleep=sleep, rand=rand, **kw)
    return client, calls, sleeps, clock


def resp(status, body=None, headers=None):
    return httpx.Response(status, json=body if body is not None else {}, headers=headers or {})


def call(client, clock, total=45):
    return client.generate("prompt", {"type": "object"}, Budget(total, clock))


def test_success_and_request_shape():
    client, calls, sleeps, clock = make([resp(200, OK_BODY)])
    assert call(client, clock) == OK_BODY
    req = calls[0]
    assert str(req.url) == "https://llm.example/v1beta/models/gemini-test:generateContent"
    assert req.headers["x-goog-api-key"] == KEY
    assert KEY not in str(req.url) and "key=" not in str(req.url)
    assert sleeps == []


def test_timeout_retried_with_exponential_backoff_then_success():
    client, calls, sleeps, clock = make([httpx.ReadTimeout("t"), httpx.ConnectTimeout("t"), resp(200, OK_BODY)])
    assert call(client, clock) == OK_BODY
    assert len(calls) == 3 and sleeps == [1.0, 2.0]  # rand=1.0 -> full base * 2**(n-1)


def test_jitter_is_random_between_zero_and_cap():
    client, _, sleeps, clock = make([resp(500), resp(200, OK_BODY)], rand=lambda: 0.25)
    call(client, clock)
    assert sleeps == [0.25]


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_retryable_statuses(status):
    client, calls, _, clock = make([resp(status), resp(200, OK_BODY)])
    assert call(client, clock) == OK_BODY and len(calls) == 2


def test_connection_error_retried():
    client, calls, _, clock = make([httpx.ConnectError("x"), resp(200, OK_BODY)])
    assert call(client, clock) == OK_BODY and len(calls) == 2


def test_gives_up_after_max_attempts():
    client, calls, sleeps, clock = make([resp(503)] * 3)
    with pytest.raises(LLMError) as e:
        call(client, clock)
    assert e.value.kind == "http_503" and len(calls) == 3 and len(sleeps) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_4xx_not_retried(status):
    client, calls, sleeps, clock = make([resp(status), resp(200, OK_BODY)])
    with pytest.raises(LLMError) as e:
        call(client, clock)
    assert e.value.kind == f"http_{status}" and len(calls) == 1 and sleeps == []


def test_200_with_non_json_body_not_retried():
    client, calls, _, clock = make([httpx.Response(200, content=b"not json")])
    with pytest.raises(LLMError):
        call(client, clock)
    assert len(calls) == 1


def test_retry_after_honoured():
    client, _, sleeps, clock = make([resp(429, headers={"retry-after": "3"}), resp(200, OK_BODY)], rand=lambda: 0.0)
    call(client, clock)
    assert sleeps == [3.0]


def test_retry_after_over_cap_goes_straight_to_fallback():
    client, calls, sleeps, clock = make([resp(429, headers={"retry-after": "30"}), resp(200, OK_BODY)])
    with pytest.raises(LLMError) as e:
        call(client, clock)
    assert "retry_after_too_long" in e.value.kind and len(calls) == 1 and sleeps == []


def test_retry_after_over_remaining_budget_goes_straight_to_fallback():
    client, calls, sleeps, clock = make([resp(503, headers={"retry-after": "8"}), resp(200, OK_BODY)])
    with pytest.raises(LLMError):
        call(client, clock, total=5)
    assert len(calls) == 1 and sleeps == []


def test_total_budget_stops_retries():
    # Each attempt "takes" 0 s but sleeps add up: base 1, 2, 4 ... against a 2.5 s budget.
    client, calls, sleeps, clock = make([resp(500)] * 5, attempts=5, backoff_max=100)
    with pytest.raises(LLMError) as e:
        call(client, clock, total=2.5)
    assert e.value.kind == "budget_exhausted" and len(calls) == 2 and sum(sleeps) < 2.5


def test_exhausted_budget_makes_no_call():
    client, calls, _, clock = make([resp(200, OK_BODY)])
    with pytest.raises(LLMError):
        call(client, clock, total=0)
    assert calls == []


def test_key_never_in_logs_or_errors(caplog):
    caplog.set_level(logging.DEBUG)
    client, _, _, clock = make([resp(401, {"error": {"message": f"bad key {KEY}"}})])
    with pytest.raises(LLMError) as e:
        call(client, clock)
    assert KEY not in str(e.value) and KEY not in repr(e.value) and KEY not in caplog.text
    assert "llm_call attempt=1 status=401" in caplog.text


def test_logs_status_latency_attempt_only(caplog):
    caplog.set_level(logging.INFO, logger="app.llm")
    client, _, _, clock = make([resp(503), resp(200, OK_BODY)])
    call(client, clock)
    lines = [r.getMessage() for r in caplog.records if r.name == "app.llm"]
    assert len(lines) == 2 and all("latency_ms=" in line and "prompt" not in line for line in lines)
