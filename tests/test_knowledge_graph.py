"""Offline tests for knowledge_graph.py (Part D).

These use a FAKE driver. They check Cypher text, parameters, data handling,
connection-error handling and cleanup. They do NOT prove that a live Neo4j
database works - that must be checked by running the app with Neo4j.
"""

import pytest
from neo4j import exceptions as neo4j_errors

from config import Neo4jSettings
from knowledge_graph import (
    DEMO_DATA,
    NEGATIVE_REVIEW_PURCHASES_QUERY,
    KnowledgeGraph,
    Neo4jConnectionError,
    Neo4jNotConfiguredError,
    build_setup_statements,
    check_connection,
)

SETTINGS = Neo4jSettings(uri="neo4j://localhost:7687", username="neo4j", password="s3cret-pw", database="neo4j")


class FakeResult:
    def __init__(self, records):
        self.records = records


class FakeDriver:
    """Records every call instead of talking to a database."""

    def __init__(self, uri, auth, records=None, connect_error=None, query_error=None):
        self.uri, self.auth = uri, auth
        self.records = records or []
        self.connect_error, self.query_error = connect_error, query_error
        self.queries = []
        self.closed = False

    def verify_connectivity(self):
        if self.connect_error:
            raise self.connect_error

    def execute_query(self, query, parameters, database_=None):
        if self.query_error:
            raise self.query_error
        self.queries.append((query, parameters, database_))
        return FakeResult(self.records)

    def close(self):
        self.closed = True


def factory_for(**kwargs):
    """Return (factory, holder) where holder[0] is the created FakeDriver."""
    holder = []

    def factory(uri, auth):
        driver = FakeDriver(uri, auth, **kwargs)
        holder.append(driver)
        return driver

    return factory, holder


# ---------------------------------------------------------- query text
def test_negative_review_query_matches_assignment():
    expected = (
        'MATCH (c:Customer)-[:WROTE]->(r:Review)\n'
        'WHERE toLower(r.sentiment) = "negative"\n'
        'MATCH (c)-[:PURCHASED]->(p:Product)\n'
        'RETURN DISTINCT c.name AS Customer, p.name AS Product\n'
        'ORDER BY Customer, Product;'
    )
    assert NEGATIVE_REVIEW_PURCHASES_QUERY == expected


def test_setup_uses_merge_not_create_for_data():
    statements = build_setup_statements()
    data_statements = [q for q, _ in statements if "CONSTRAINT" not in q]
    assert len(data_statements) == 4
    for query in data_statements:
        assert "MERGE" in query
        assert "CREATE " not in query  # CREATE would make duplicates on rerun
    joined = "\n".join(data_statements)
    for rel in ("PURCHASED", "BELONGS_TO", "WROTE", "ABOUT"):
        assert f":{rel}]" in joined
    assert "synthetic = true" in joined


def test_setup_parameters_contain_demo_data():
    params = {k: v for _, p in build_setup_statements() for k, v in p.items()}
    assert params["customers"] == ["Rahul", "Priya"]
    assert {p["category"] for p in params["products"]} == {"Electronics", "Fitness", "Home"}
    assert len(params["purchases"]) == 3
    negative = [r for r in params["reviews"] if r["sentiment"] == "Negative"]
    assert negative == [r for r in DEMO_DATA["reviews"] if r["customer"] == "Rahul"]


def test_demo_data_logic_offline():
    """Simulate the query in plain Python over the demo data (NOT a Neo4j run)."""
    negative_customers = {r["customer"] for r in DEMO_DATA["reviews"] if r["sentiment"].lower() == "negative"}
    rows = sorted({(p["customer"], p["product"]) for p in DEMO_DATA["purchases"] if p["customer"] in negative_customers})
    assert rows == [("Rahul", "Wireless Mouse"), ("Rahul", "Yoga Mat")]


def test_invalid_demo_data_rejected():
    bad = {**DEMO_DATA, "purchases": [{"customer": "Ghost", "product": "Yoga Mat"}]}
    with pytest.raises(ValueError, match="unknown customer"):
        build_setup_statements(bad)


# ------------------------------------------------------- driver handling
def test_initialize_runs_all_statements_on_configured_database():
    factory, holder = factory_for()
    with KnowledgeGraph(SETTINGS, factory) as graph:
        count = graph.initialize_demo_graph()
    driver = holder[0]
    assert count == len(driver.queries) == len(build_setup_statements())
    assert all(db == "neo4j" for _, _, db in driver.queries)
    assert driver.closed  # `with` closed the driver


def test_query_returns_rows_from_driver():
    records = [{"Customer": "Rahul", "Product": "Wireless Mouse"}]
    factory, holder = factory_for(records=records)
    with KnowledgeGraph(SETTINGS, factory) as graph:
        rows = graph.find_negative_reviewer_purchases()
    assert rows == records
    assert holder[0].queries[0][0] == NEGATIVE_REVIEW_PURCHASES_QUERY


def test_not_configured_raises_clear_error():
    empty = Neo4jSettings(uri=None, username=None, password=None, database="neo4j")
    with pytest.raises(Neo4jNotConfiguredError, match="NEO4J_URI"):
        KnowledgeGraph(empty).connect()


def test_settings_from_env_are_missing_in_tests():
    status = check_connection()
    assert status == {
        "configured": False, "connected": False,
        "message": "Not configured. Missing: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD",
    }


@pytest.mark.parametrize(
    "error, text",
    [
        (neo4j_errors.AuthError("bad creds s3cret-pw"), "username or password"),
        (neo4j_errors.ServiceUnavailable("down"), "Cannot reach"),
        (ValueError("bad uri"), "configuration is invalid"),
    ],
)
def test_connection_errors_are_friendly_and_hide_password(error, text):
    factory, holder = factory_for(connect_error=error)
    status = check_connection(SETTINGS, factory)
    assert status["configured"] is True
    assert status["connected"] is False
    assert text in status["message"]
    assert "s3cret-pw" not in status["message"]
    assert holder[0].closed  # driver cleaned up after failure


def test_query_error_is_translated():
    factory, _ = factory_for(query_error=neo4j_errors.ServiceUnavailable("lost"))
    graph = KnowledgeGraph(SETTINGS, factory)
    with pytest.raises(Neo4jConnectionError):
        graph.find_negative_reviewer_purchases()
    graph.close()


def test_settings_repr_hides_password():
    assert "s3cret-pw" not in repr(SETTINGS)
