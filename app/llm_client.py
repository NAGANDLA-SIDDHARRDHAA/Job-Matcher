"""Small Gemini client over httpx: timeouts, hand-written retry with backoff and jitter,
one overall time budget. No Google SDK, no retry library.

Never logged: the API key, the prompt, the resume text, the model output. The key is sent in the
x-goog-api-key header, never in the URL, and error messages are built here from fixed text, so
they cannot contain it.

Field names marked UNCONFIRMED below were not visible in the Google pages I could fetch; the first
real call (made by the maintainer) is the check. They live in build_request() only.
"""
import logging
import random
import time

import httpx

log = logging.getLogger("app.llm")


class LLMError(Exception):
    """The LLM could not give a response. kind is a short, fixed, key-free label."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


class Budget:
    """One overall time budget for a whole /profile request (all attempts and sleeps)."""

    def __init__(self, total_seconds: float, clock=time.monotonic):
        self.clock = clock
        self.deadline = clock() + total_seconds

    def remaining(self) -> float:
        return self.deadline - self.clock()


def build_request(prompt: str, schema: dict) -> dict:
    """generateContent request body. UNCONFIRMED against Google's REST docs: contents/parts/text,
    generationConfig, responseMimeType and responseSchema (the docs I could read show the SDK names
    response_mime_type and response_schema inside config/generationConfig)."""
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema},
    }


def _retry_after_seconds(resp):
    """Retry-After as a number of seconds, or None (HTTP-date form is not supported)."""
    raw = resp.headers.get("retry-after")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


class GeminiClient:
    def __init__(self, api_key, model, base_url, timeout=20.0, max_attempts=3,
                 retry_after_cap=10.0, backoff_base=1.0, backoff_max=8.0,
                 http_client=None, sleep=time.sleep, rand=random.random):
        self._api_key = api_key
        self.model = model
        self.url = f"{base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.retry_after_cap = retry_after_cap
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self._http = http_client or httpx.Client()
        self._sleep = sleep
        self._rand = rand

    def close(self):
        self._http.close()

    def generate(self, prompt: str, schema: dict, budget: Budget) -> dict:
        """POST one generateContent call with retries. Returns the parsed JSON response body.
        Retries only timeouts, connection errors, 429 and 5xx. Raises LLMError otherwise."""
        body = build_request(prompt, schema)
        headers = {"x-goog-api-key": self._api_key, "content-type": "application/json"}
        last_kind = "unknown"
        for attempt in range(1, self.max_attempts + 1):
            remaining = budget.remaining()
            if remaining <= 0:
                raise LLMError("budget_exhausted")
            started = time.perf_counter()
            status, retry_after, data = None, None, None
            try:
                resp = self._http.post(self.url, json=body, headers=headers,
                                       timeout=min(self.timeout, remaining))
                status = resp.status_code
                retry_after = _retry_after_seconds(resp)
                if status == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        data = None
                kind = None
            except httpx.TimeoutException:
                kind = "timeout"
            except httpx.TransportError:
                kind = "connection_error"
            latency_ms = int((time.perf_counter() - started) * 1000)
            log.info("llm_call attempt=%d status=%s latency_ms=%d", attempt, status or kind, latency_ms)

            if kind is None:
                if status == 200:
                    if data is None:
                        raise LLMError("bad_response_body")  # 200 but not JSON: not retried
                    return data
                if status != 429 and status < 500:
                    raise LLMError(f"http_{status}")  # 400, 401, 403, 404, ...: never retried
                kind = f"http_{status}"
            last_kind = kind
            if attempt == self.max_attempts:
                break
            delay = self._rand() * min(self.backoff_max, self.backoff_base * 2 ** (attempt - 1))
            if retry_after is not None:
                if retry_after > self.retry_after_cap or retry_after >= budget.remaining():
                    raise LLMError(f"{kind}_retry_after_too_long")
                delay = max(delay, retry_after)
            if delay >= budget.remaining():
                raise LLMError("budget_exhausted")
            self._sleep(delay)
        raise LLMError(last_kind)


def make_client(settings):
    """None when there is no API key: the caller then uses the fallback."""
    if not settings.llm_api_key:
        return None
    return GeminiClient(
        settings.llm_api_key, settings.llm_model, settings.llm_base_url,
        timeout=settings.llm_timeout, max_attempts=settings.llm_max_attempts,
        retry_after_cap=settings.llm_retry_after_cap, backoff_base=settings.llm_backoff_base,
        backoff_max=settings.llm_backoff_max,
    )
