"""Shared pytest setup.

Makes the project root importable (so tests can `import data_cleaning`) and
guarantees tests never use real credentials from a local .env file.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch):
    """Remove secrets from the environment for every test.

    Tests that need a key set a fake one themselves.
    """
    for name in ("GEMINI_API_KEY", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(name, raising=False)
