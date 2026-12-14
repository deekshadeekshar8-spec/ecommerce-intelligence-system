"""Part B - Review sentiment analysis with Google Gemini (google-genai SDK).

How it works:
  1. validate_review_text()      - reject empty / non-text / huge input
  2. build_prompt()              - tell Gemini exactly what to do
  3. client.models.generate_content(...) with a JSON schema, so Gemini must
     answer as {"sentiment": ..., "explanation": ...}
  4. parse_sentiment_response()  - check the JSON ourselves anyway
  5. errors become friendly SentimentAnalysisError subclasses

Safety rules:
  * The API key comes ONLY from the GEMINI_API_KEY environment variable.
  * Error messages are passed through _redact() so the key never leaks.
  * If the API fails, an exception is raised. We NEVER invent a result.
  * MockGeminiClient exists only for tests. Its results are labelled
    SOURCE_MOCK and must never be shown as real Gemini output.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from config import (
    BATCH_DELAY_SECONDS,
    GEMINI_TIMEOUT_SECONDS,
    SENTIMENT_LABELS,
    get_gemini_api_key,
    get_gemini_model,
)

MAX_REVIEW_LENGTH = 5000

SOURCE_GEMINI = "Gemini API (live)"
SOURCE_MOCK = "MOCK TEST DATA - not a real Gemini result"

# JSON schema sent to Gemini: forces the two fields and the four labels.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": list(SENTIMENT_LABELS)},
        "explanation": {"type": "string"},
    },
    "required": ["sentiment", "explanation"],
}

SYSTEM_INSTRUCTION = (
    "You are a precise sentiment classifier for e-commerce product reviews. "
    "Classify the review into exactly one label:\n"
    "- Positive: clear satisfaction.\n"
    "- Negative: clear dissatisfaction.\n"
    "- Neutral: mild, noncommittal or purely factual, with no strong feeling either way.\n"
    "- Mixed: contains BOTH a meaningful positive point AND a meaningful negative point.\n"
    'Reply ONLY with JSON: {"sentiment": "<label>", "explanation": "<one short sentence>"}.'
)


# ------------------------------------------------------------------- errors
class SentimentAnalysisError(Exception):
    """Base class. str(error) is always safe to show to a user."""


class InvalidReviewError(SentimentAnalysisError, ValueError):
    """The review text itself is unusable (empty, not text, too long)."""


class MissingAPIKeyError(SentimentAnalysisError):
    """GEMINI_API_KEY is not configured."""


class InvalidResponseError(SentimentAnalysisError):
    """Gemini answered, but not with valid JSON in the required format."""


class RateLimitError(SentimentAnalysisError):
    """Too many requests (HTTP 429)."""


class GeminiAPIError(SentimentAnalysisError):
    """Any other error returned by the Gemini service."""


class NetworkError(SentimentAnalysisError):
    """Could not reach the Gemini service."""


# ------------------------------------------------------------------- result
@dataclass(frozen=True)
class SentimentResult:
    """One validated sentiment prediction."""

    sentiment: str
    explanation: str
    source: str  # SOURCE_GEMINI or SOURCE_MOCK
    model: str

    @property
    def is_real_gemini_result(self) -> bool:
        return self.source == SOURCE_GEMINI

    def to_dict(self) -> dict[str, str]:
        return {"sentiment": self.sentiment, "explanation": self.explanation}


# ---------------------------------------------------------------- helpers
def validate_review_text(review_text: object) -> str:
    """Return cleaned review text, or raise InvalidReviewError."""
    if not isinstance(review_text, str):
        raise InvalidReviewError("Review text must be a string.")
    cleaned = review_text.strip()
    if not cleaned:
        raise InvalidReviewError("Review text is empty. Please enter a review.")
    if len(cleaned) > MAX_REVIEW_LENGTH:
        raise InvalidReviewError(
            f"Review is too long ({len(cleaned)} characters). Maximum is {MAX_REVIEW_LENGTH}."
        )
    return cleaned


def build_prompt(review_text: str) -> str:
    """The user message sent to Gemini (the rules are in SYSTEM_INSTRUCTION)."""
    return f"Classify the sentiment of this product review.\n\nReview: \"\"\"{review_text}\"\"\""


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers that some models add around JSON."""
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.DOTALL)
    return match.group(1) if match else text


def parse_sentiment_response(raw_text: object) -> dict[str, str]:
    """Validate Gemini's raw text answer and return {"sentiment", "explanation"}.

    Checks: valid JSON object, sentiment is one of the four labels
    (case-insensitive, normalized to e.g. "Mixed"), explanation non-empty.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise InvalidResponseError("Gemini returned an empty response.")

    try:
        data = json.loads(_strip_code_fences(raw_text))
    except json.JSONDecodeError as error:
        raise InvalidResponseError(f"Gemini's response was not valid JSON ({error.msg}).") from None

    if not isinstance(data, dict):
        raise InvalidResponseError("Gemini's JSON must be an object with 'sentiment' and 'explanation'.")

    sentiment = data.get("sentiment")
    labels_by_lower = {label.lower(): label for label in SENTIMENT_LABELS}
    if not isinstance(sentiment, str) or sentiment.strip().lower() not in labels_by_lower:
        raise InvalidResponseError(
            f"Invalid sentiment label {sentiment!r}. Allowed: {', '.join(SENTIMENT_LABELS)}."
        )

    explanation = data.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise InvalidResponseError("Gemini's explanation is missing or empty.")

    return {"sentiment": labels_by_lower[sentiment.strip().lower()], "explanation": explanation.strip()}


def _redact(message: str) -> str:
    """Remove the API key from a message, if it somehow appears in it."""
    key = get_gemini_api_key()
    if key:
        message = message.replace(key, "***")
    # Also hide anything that looks like a Google API key.
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "***", message)


def _translate_api_exception(error: Exception) -> SentimentAnalysisError:
    """Turn SDK / network exceptions into friendly, key-free errors."""
    from google.genai import errors as genai_errors  # imported lazily
    import httpx

    if isinstance(error, genai_errors.APIError):
        code = getattr(error, "code", None)
        detail = _redact(str(getattr(error, "message", "") or ""))[:300]
        if code == 429:
            return RateLimitError(
                "Gemini rate limit or quota reached (HTTP 429). Wait a minute and try again."
            )
        if code in (401, 403):
            return GeminiAPIError(
                f"Gemini rejected the API key (HTTP {code}). Check GEMINI_API_KEY in your .env file."
            )
        if code == 404:
            return GeminiAPIError(
                f"Gemini model '{get_gemini_model()}' was not found (HTTP 404). "
                "Set GEMINI_MODEL in .env to a current model name."
            )
        return GeminiAPIError(f"Gemini API error (HTTP {code}): {detail or 'no details'}")

    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return NetworkError(
            f"Gemini did not answer within {GEMINI_TIMEOUT_SECONDS:g} seconds. "
            "The model may be busy - try again, or set GEMINI_MODEL to a faster model."
        )
    if isinstance(error, (httpx.TransportError, ConnectionError)):
        return NetworkError("Could not reach the Gemini API. Check your internet connection.")

    return GeminiAPIError(f"Unexpected error calling Gemini: {type(error).__name__}")


def create_gemini_client():
    """Create a real google-genai client. Raises MissingAPIKeyError if no key."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not set. Locally: copy .env.example to .env, add your key "
            "and restart the app. On Streamlit Cloud: add GEMINI_API_KEY under the app's "
            "Settings → Secrets."
        )
    from google import genai
    from google.genai import types

    # timeout: never let the dashboard wait forever.
    # attempts=1: no hidden SDK retries - batch mode does its own, visible retries.
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=int(GEMINI_TIMEOUT_SECONDS * 1000),  # milliseconds
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


# -------------------------------------------------------------- main API
def analyze_sentiment(
    review_text: str,
    client: Any | None = None,
    model: str | None = None,
) -> SentimentResult:
    """Classify one review with Gemini and return a validated SentimentResult.

    Args:
        review_text: the review to classify.
        client: optional client object. Leave as None to use the real Gemini
            API. Tests pass a fake client here so no internet is needed.
        model: optional model name; defaults to config.get_gemini_model().

    Raises a SentimentAnalysisError subclass on any problem. Never returns a
    made-up result.
    """
    text = validate_review_text(review_text)
    model_name = model or get_gemini_model()
    is_mock = isinstance(client, MockGeminiClient)
    if client is None:
        client = create_gemini_client()

    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_json_schema=RESPONSE_SCHEMA,
        temperature=0.0,
    )

    try:
        response = client.models.generate_content(
            model=model_name, contents=build_prompt(text), config=config
        )
    except SentimentAnalysisError:
        raise
    except Exception as error:  # noqa: BLE001 - translated into a safe error
        raise _translate_api_exception(error) from None

    parsed = parse_sentiment_response(getattr(response, "text", None))
    return SentimentResult(
        sentiment=parsed["sentiment"],
        explanation=parsed["explanation"],
        source=SOURCE_MOCK if is_mock else SOURCE_GEMINI,
        model=model_name,
    )


def analyze_batch(
    reviews: Iterable[tuple[str, str]],
    client: Any | None = None,
    model: str | None = None,
    delay_seconds: float = BATCH_DELAY_SECONDS,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Analyze several (review_id, text) pairs one at a time.

    Rate-limit handling: waits `delay_seconds` between calls; on HTTP 429 it
    waits longer (exponential backoff) and retries up to `max_retries` times.
    If still rate-limited, the remaining reviews are marked "skipped" -
    nothing is invented.

    Returns one dict per review with keys: review_id, status ("ok", "error",
    "skipped"), sentiment, explanation, source, error.
    """
    reviews = list(reviews)
    if client is None:
        client = create_gemini_client()  # fail fast if no key

    results: list[dict[str, Any]] = []
    stop_reason: str | None = None

    for position, (review_id, text) in enumerate(reviews):
        row: dict[str, Any] = {
            "review_id": review_id, "status": "skipped",
            "sentiment": None, "explanation": None, "source": None, "error": None,
        }
        if stop_reason:
            row["error"] = stop_reason
            results.append(row)
            continue

        if position > 0 and delay_seconds > 0:
            sleep(delay_seconds)

        for attempt in range(max_retries + 1):
            try:
                result = analyze_sentiment(text, client=client, model=model)
                row.update(status="ok", sentiment=result.sentiment,
                           explanation=result.explanation, source=result.source)
                break
            except RateLimitError as error:
                if attempt < max_retries:
                    sleep(max(delay_seconds, 1.0) * (2 ** (attempt + 1)))
                    continue
                row.update(status="error", error=str(error))
                stop_reason = "Skipped because the Gemini rate limit was reached."
            except SentimentAnalysisError as error:
                row.update(status="error", error=str(error))
                break
        results.append(row)

    return results


# ------------------------------------------------------------- test mock
class MockGeminiClient:
    """A fake Gemini client for tests and offline demos. NOT real AI.

    Usage: MockGeminiClient('{"sentiment": "Mixed", "explanation": "..."}')
    or MockGeminiClient(error=SomeException()). Results produced with this
    client are labelled SOURCE_MOCK.
    """

    def __init__(self, response_text: str | list[str] | None = None, error: Exception | list | None = None):
        self._responses = list(response_text) if isinstance(response_text, list) else [response_text]
        self._errors = list(error) if isinstance(error, list) else [error]
        self.calls: list[dict[str, Any]] = []
        self.models = self  # so client.models.generate_content(...) works

    def generate_content(self, model: str, contents: str, config: Any = None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        index = len(self.calls) - 1
        error = self._errors[min(index, len(self._errors) - 1)]
        if error is not None:
            raise error
        text = self._responses[min(index, len(self._responses) - 1)]

        class _Response:  # mimics the SDK response object
            pass

        response = _Response()
        response.text = text
        return response
