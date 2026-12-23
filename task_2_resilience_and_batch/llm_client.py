import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class LLMClientError(Exception):
    def __init__(self, status_code: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass
class LLMResult:
    data: dict
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    attempts: int


def call_gemini_json(
    prompt: str,
    api_key: str | None = None,
    model: str | None = None,
    max_retries: int = 3,
    base_delay_sec: float = 1.0,
    timeout_sec: float = 25.0,
    endpoint_url: str | None = None,
) -> LLMResult:
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise LLMClientError(502, "MISSING_API_KEY", "Upstream API key is not configured.")

    model_name = (model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").removeprefix("models/")
    url = endpoint_url or (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={key}"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")

    retryable_http = {429, 500, 502, 503, 504}
    last_error: LLMClientError | None = None

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))

            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            usage = body.get("usageMetadata", {})
            return LLMResult(
                data=parsed,
                prompt_tokens=int(usage.get("promptTokenCount", 0)),
                completion_tokens=int(usage.get("candidatesTokenCount", 0)),
                total_tokens=int(usage.get("totalTokenCount", 0)),
                attempts=attempt,
            )
        except urllib.error.HTTPError as exc:
            _ = exc.read()
            is_retryable = exc.code in retryable_http
            if exc.code == 429:
                last_error = LLMClientError(503, "RATE_LIMITED", "Upstream is rate-limited; please retry.", retryable=True)
            else:
                status = 503 if exc.code in {503, 504} else 502
                last_error = LLMClientError(status, "UPSTREAM_HTTP_ERROR", "Upstream model request failed.", retryable=is_retryable)
        except (TimeoutError, urllib.error.URLError):
            last_error = LLMClientError(503, "UPSTREAM_TIMEOUT", "Upstream model timed out; please retry.", retryable=True)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            last_error = LLMClientError(502, "INVALID_MODEL_OUTPUT", "Upstream returned invalid JSON; retrying.", retryable=True)


        if attempt < max_retries and last_error.retryable:
            time.sleep(base_delay_sec * (2 ** (attempt - 1)))
        else:
            break

    raise last_error or LLMClientError(502, "UPSTREAM_ERROR", "Upstream model failed.")
