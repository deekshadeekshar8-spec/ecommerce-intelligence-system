"""Central configuration for the project.

Everything that you might want to change (file paths, the Gemini model name,
allowed sentiment labels, Neo4j settings) lives here, so other modules never
hardcode these values.

Secrets (API keys, passwords) are NEVER written in this file. They are read
from environment variables. For local development, python-dotenv loads them
from a ".env" file (see ".env.example").
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file = project root.
PROJECT_ROOT = Path(__file__).resolve().parent

# Load variables from .env into the environment (does nothing if .env is absent).
# override=False means real environment variables win over the .env file.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ---------------------------------------------------------------- data files
DATA_DIR = PROJECT_ROOT / "data"
ORDERS_CSV = DATA_DIR / "orders.csv"
REVIEWS_CSV = DATA_DIR / "reviews.csv"

# Currency symbol used in the dashboard. The CSV has no currency column, so
# this is a display choice only - change it to "$", "€", etc. if you prefer.
CURRENCY_SYMBOL = "₹"

# ---------------------------------------------------------------- sentiment
# The four labels the whole project agrees on.
SENTIMENT_LABELS: tuple[str, ...] = ("Positive", "Negative", "Neutral", "Mixed")

# Fixed, alphabetical label order used for the confusion matrix.
EVALUATION_LABEL_ORDER: list[str] = ["Mixed", "Negative", "Neutral", "Positive"]

# ---------------------------------------------------------------- Gemini
# To change the model: set GEMINI_MODEL in your .env file, or edit the default
# below. See https://ai.google.dev/gemini-api/docs/models for current names.
# Flash-Lite is used because sentiment labelling is a simple task: in testing
# (Dec 2026) it answered in ~1 s and labelled all 4 sample reviews correctly,
# while gemini-3.8-flash took 35-260 s per review because of its "thinking" step.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Maximum seconds to wait for one Gemini answer before showing an error.
GEMINI_TIMEOUT_SECONDS = 60.0

# Seconds to wait between calls in batch mode (protects free-tier rate limits).
BATCH_DELAY_SECONDS = 4.0


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from the environment, or None if not set.

    Placeholder values copied from .env.example are treated as "not set".
    """
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key.startswith("your-"):
        return None
    return key


def get_gemini_model() -> str:
    """Return the Gemini model name (env var GEMINI_MODEL overrides default)."""
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


# ---------------------------------------------------------------- Neo4j
@dataclass(frozen=True)
class Neo4jSettings:
    """Neo4j connection settings read from environment variables."""

    uri: str | None
    username: str | None
    password: str | None
    database: str

    def missing_fields(self) -> list[str]:
        """Names of required environment variables that are not set."""
        missing = []
        if not self.uri:
            missing.append("NEO4J_URI")
        if not self.username:
            missing.append("NEO4J_USERNAME")
        if not self.password:
            missing.append("NEO4J_PASSWORD")
        return missing

    def is_configured(self) -> bool:
        return not self.missing_fields()

    def __repr__(self) -> str:  # never print the password
        return (
            f"Neo4jSettings(uri={self.uri!r}, username={self.username!r}, "
            f"password={'***' if self.password else None}, database={self.database!r})"
        )


def get_neo4j_settings() -> Neo4jSettings:
    """Read Neo4j settings from the environment. Placeholders count as missing."""

    def clean(name: str) -> str | None:
        value = os.getenv(name, "").strip()
        return None if not value or value.startswith("your-") else value

    return Neo4jSettings(
        uri=clean("NEO4J_URI"),
        username=clean("NEO4J_USERNAME"),
        password=clean("NEO4J_PASSWORD"),
        database=clean("NEO4J_DATABASE") or "neo4j",
    )
