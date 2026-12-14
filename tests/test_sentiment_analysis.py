"""Tests for sentiment_analysis.py (Part B).

All tests use MockGeminiClient - no API key and no internet needed.
These tests prove our parsing/validation/error handling works; they do NOT
prove that a live Gemini call works.
"""

import json

import httpx
import pytest
from google.genai import errors as genai_errors

from sentiment_analysis import (
    SOURCE_GEMINI,
    SOURCE_MOCK,
    GeminiAPIError,
    InvalidResponseError,
    InvalidReviewError,
    MissingAPIKeyError,
    MockGeminiClient,
    NetworkError,
    RateLimitError,
    SentimentAnalysisError,
    analyze_batch,
    analyze_sentiment,
    parse_sentiment_response,
    validate_review_text,
)

VALID_JSON = json.dumps(
    {"sentiment": "Mixed", "explanation": "The product initially worked, but the battery failed within a week."}
)
FAKE_KEY = "AIzaFAKEKEYFORTESTS1234567890abcdef"


def api_error(code: int, message: str = "boom") -> genai_errors.APIError:
    """Build a real google-genai error object with the given HTTP code."""
    body = {"error": {"code": code, "message": message, "status": "TEST"}}
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, body)


# ---------------------------------------------------------------- parsing
def test_valid_json_is_parsed():
    assert parse_sentiment_response(VALID_JSON) == {
        "sentiment": "Mixed",
        "explanation": "The product initially worked, but the battery failed within a week.",
    }


def test_label_case_is_normalized_and_code_fences_removed():
    raw = '```json\n{"sentiment": "negative", "explanation": "Broken on arrival."}\n```'
    assert parse_sentiment_response(raw)["sentiment"] == "Negative"


@pytest.mark.parametrize("label", ["Very Positive", "Happy", "", None, 5])
def test_invalid_sentiment_labels_are_rejected(label):
    raw = json.dumps({"sentiment": label, "explanation": "x"})
    with pytest.raises(InvalidResponseError, match="Invalid sentiment"):
        parse_sentiment_response(raw)


@pytest.mark.parametrize("raw", ["not json", '{"sentiment": "Mixed"', "", None, "[1, 2]"])
def test_malformed_json_is_rejected(raw):
    with pytest.raises(InvalidResponseError):
        parse_sentiment_response(raw)


@pytest.mark.parametrize("explanation", ["", "   ", None, 42])
def test_empty_explanation_is_rejected(explanation):
    raw = json.dumps({"sentiment": "Positive", "explanation": explanation})
    with pytest.raises(InvalidResponseError, match="explanation"):
        parse_sentiment_response(raw)


# ------------------------------------------------------------ input checks
@pytest.mark.parametrize("text", ["", "    ", None, 123])
def test_empty_or_non_text_review_is_rejected(text):
    with pytest.raises(InvalidReviewError):
        validate_review_text(text)


def test_too_long_review_is_rejected():
    with pytest.raises(InvalidReviewError, match="too long"):
        validate_review_text("a" * 6000)


def test_empty_review_never_calls_api():
    client = MockGeminiClient(VALID_JSON)
    with pytest.raises(InvalidReviewError):
        analyze_sentiment("  ", client=client)
    assert client.calls == []


# ------------------------------------------------------------- end to end
def test_analyze_with_mock_is_labelled_as_mock():
    client = MockGeminiClient(VALID_JSON)
    result = analyze_sentiment("Works fine but the battery died in a week.", client=client, model="test-model")
    assert result.sentiment == "Mixed"
    assert result.source == SOURCE_MOCK
    assert result.is_real_gemini_result is False
    # The request asked for JSON output with our schema.
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["config"].response_mime_type == "application/json"
    assert "battery died" in call["contents"]


def test_non_mock_client_is_labelled_as_gemini():
    """A client that is not MockGeminiClient is treated as the real API."""

    class FakeSdkClient:
        def __init__(self):
            self.models = self

        def generate_content(self, **kwargs):
            return type("R", (), {"text": VALID_JSON})()

    result = analyze_sentiment("Nice", client=FakeSdkClient())
    assert result.source == SOURCE_GEMINI


# ------------------------------------------------------------ missing key
def test_missing_api_key_is_handled(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY is not set"):
        analyze_sentiment("Great product")


def test_placeholder_api_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-api-key-here")
    with pytest.raises(MissingAPIKeyError):
        analyze_sentiment("Great product")


# ------------------------------------------------------------ API failures
@pytest.mark.parametrize(
    "error, expected_type",
    [
        (api_error(429), RateLimitError),
        (api_error(401), GeminiAPIError),
        (api_error(404), GeminiAPIError),
        (api_error(500), GeminiAPIError),
        (httpx.ConnectError("no route"), NetworkError),
        (TimeoutError(), NetworkError),
        (RuntimeError("weird"), GeminiAPIError),
    ],
)
def test_api_failures_raise_and_do_not_fabricate(error, expected_type):
    client = MockGeminiClient(VALID_JSON, error=error)
    with pytest.raises(expected_type):
        analyze_sentiment("Great product", client=client)


def test_timeout_gives_clear_message():
    client = MockGeminiClient(error=httpx.ReadTimeout("slow"))
    with pytest.raises(NetworkError, match="did not answer within"):
        analyze_sentiment("Great product", client=client)


def test_real_client_has_timeout_and_no_hidden_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    from config import GEMINI_TIMEOUT_SECONDS
    from sentiment_analysis import create_gemini_client

    options = create_gemini_client()._api_client._http_options
    assert options.timeout == int(GEMINI_TIMEOUT_SECONDS * 1000)
    assert options.retry_options.attempts == 1


def test_invalid_model_output_raises():
    client = MockGeminiClient('{"sentiment": "Ecstatic", "explanation": "x"}')
    with pytest.raises(InvalidResponseError):
        analyze_sentiment("Great product", client=client)


def test_api_key_never_appears_in_error_messages(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    client = MockGeminiClient(error=api_error(400, f"bad request with key={FAKE_KEY}"))
    with pytest.raises(SentimentAnalysisError) as error:
        analyze_sentiment("Great product", client=client)
    assert FAKE_KEY not in str(error.value)
    assert "***" in str(error.value)


# ------------------------------------------------------------------ batch
def test_batch_success_with_delay():
    sleeps = []
    client = MockGeminiClient(VALID_JSON)
    results = analyze_batch([("R1", "a"), ("R2", "b")], client=client, delay_seconds=2, sleep=sleeps.append)
    assert [r["status"] for r in results] == ["ok", "ok"]
    assert all(r["source"] == SOURCE_MOCK for r in results)
    assert sleeps == [2]  # waited once, between the two calls


def test_batch_retries_after_rate_limit_then_succeeds():
    sleeps = []
    client = MockGeminiClient([None, VALID_JSON], error=[api_error(429), None])
    results = analyze_batch([("R1", "a")], client=client, delay_seconds=1, sleep=sleeps.append)
    assert results[0]["status"] == "ok"
    assert len(client.calls) == 2 and sleeps == [2.0]


def test_batch_stops_on_persistent_rate_limit_without_inventing_results():
    client = MockGeminiClient(error=api_error(429))
    results = analyze_batch([("R1", "a"), ("R2", "b")], client=client, delay_seconds=0, max_retries=1, sleep=lambda s: None)
    assert results[0]["status"] == "error"
    assert results[1]["status"] == "skipped"
    assert all(r["sentiment"] is None for r in results)


def test_batch_continues_after_single_bad_review():
    client = MockGeminiClient(VALID_JSON)
    results = analyze_batch([("R1", ""), ("R2", "good")], client=client, delay_seconds=0, sleep=lambda s: None)
    assert [r["status"] for r in results] == ["error", "ok"]


def test_batch_without_key_fails_fast(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        analyze_batch([("R1", "a")])
