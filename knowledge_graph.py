"""Part D - Neo4j knowledge graph (official neo4j Python driver).

Graph model:

    (Customer)-[:PURCHASED]->(Product)-[:BELONGS_TO]->(Category)
    (Customer)-[:WROTE]->(Review)-[:ABOUT]->(Product)

IMPORTANT: the orders and reviews CSV files contain no customer IDs, so the
graph uses a separate SYNTHETIC DEMONSTRATION DATASET (Rahul and Priya).
These are NOT real transactions. Every node created here gets the property
`synthetic: true` so it can always be told apart from real data.

All writes use MERGE, so running the setup twice creates no duplicates.
Credentials come only from environment variables (see config.py).
"""

from __future__ import annotations

from typing import Any, Callable

from config import Neo4jSettings, get_neo4j_settings

# ------------------------------------------------- synthetic demo dataset
DEMO_DATA: dict[str, Any] = {
    "customers": ["Rahul", "Priya"],
    "products": [
        {"name": "Wireless Mouse", "category": "Electronics"},
        {"name": "Yoga Mat", "category": "Fitness"},
        {"name": "Desk Lamp", "category": "Home"},
    ],
    "purchases": [
        {"customer": "Rahul", "product": "Wireless Mouse"},
        {"customer": "Rahul", "product": "Yoga Mat"},
        {"customer": "Priya", "product": "Desk Lamp"},
    ],
    "reviews": [
        {
            "id": "DEMO-REV-1", "customer": "Rahul", "product": "Wireless Mouse",
            "sentiment": "Negative", "text": "Synthetic demo review: the mouse stopped working.",
        },
        {
            "id": "DEMO-REV-2", "customer": "Priya", "product": "Desk Lamp",
            "sentiment": "Positive", "text": "Synthetic demo review: great lamp, very bright.",
        },
    ],
}

# ---------------------------------------------------------------- Cypher
# Uniqueness constraints make MERGE fast and stop duplicate names.
CONSTRAINT_STATEMENTS: list[str] = [
    "CREATE CONSTRAINT customer_name IF NOT EXISTS FOR (c:Customer) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT product_name IF NOT EXISTS FOR (p:Product) REQUIRE p.name IS UNIQUE",
    "CREATE CONSTRAINT category_name IF NOT EXISTS FOR (c:Category) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT review_id IF NOT EXISTS FOR (r:Review) REQUIRE r.id IS UNIQUE",
]

# $parameters are filled in by the driver (safer than building strings).
MERGE_CUSTOMERS = """
UNWIND $customers AS name
MERGE (c:Customer {name: name})
SET c.synthetic = true
"""

MERGE_PRODUCTS_AND_CATEGORIES = """
UNWIND $products AS item
MERGE (p:Product {name: item.name})
SET p.synthetic = true
MERGE (cat:Category {name: item.category})
SET cat.synthetic = true
MERGE (p)-[:BELONGS_TO]->(cat)
"""

MERGE_PURCHASES = """
UNWIND $purchases AS purchase
MATCH (c:Customer {name: purchase.customer})
MATCH (p:Product {name: purchase.product})
MERGE (c)-[rel:PURCHASED]->(p)
SET rel.synthetic = true
"""

MERGE_REVIEWS = """
UNWIND $reviews AS review
MATCH (c:Customer {name: review.customer})
MATCH (p:Product {name: review.product})
MERGE (r:Review {id: review.id})
SET r.sentiment = review.sentiment, r.text = review.text, r.synthetic = true
MERGE (c)-[:WROTE]->(r)
MERGE (r)-[:ABOUT]->(p)
"""

# The assignment's query, unchanged.
NEGATIVE_REVIEW_PURCHASES_QUERY = """
MATCH (c:Customer)-[:WROTE]->(r:Review)
WHERE toLower(r.sentiment) = "negative"
MATCH (c)-[:PURCHASED]->(p:Product)
RETURN DISTINCT c.name AS Customer, p.name AS Product
ORDER BY Customer, Product;
""".strip()

# Plain-English explanation of each line, shown in the dashboard.
QUERY_EXPLANATION: list[tuple[str, str]] = [
    ("MATCH (c:Customer)-[:WROTE]->(r:Review)",
     "Find every customer (c) who wrote a review (r)."),
    ('WHERE toLower(r.sentiment) = "negative"',
     "Keep only reviews whose sentiment is negative. toLower() makes the check "
     "case-insensitive, so 'Negative' and 'NEGATIVE' both match."),
    ("MATCH (c)-[:PURCHASED]->(p:Product)",
     "For those same customers, find every product (p) they purchased - "
     "not only the product they complained about."),
    ("RETURN DISTINCT c.name AS Customer, p.name AS Product",
     "Return customer and product names as two columns. DISTINCT removes "
     "duplicate rows (e.g. a customer with two negative reviews)."),
    ("ORDER BY Customer, Product;",
     "Sort alphabetically by customer, then product, so results are predictable."),
]


def build_setup_statements(data: dict[str, Any] = DEMO_DATA) -> list[tuple[str, dict[str, Any]]]:
    """Return the ordered (cypher, parameters) pairs that build the demo graph.

    Pure function - no database needed - so it can be tested offline.
    """
    _validate_demo_data(data)
    statements: list[tuple[str, dict[str, Any]]] = [(stmt, {}) for stmt in CONSTRAINT_STATEMENTS]
    statements += [
        (MERGE_CUSTOMERS, {"customers": data["customers"]}),
        (MERGE_PRODUCTS_AND_CATEGORIES, {"products": data["products"]}),
        (MERGE_PURCHASES, {"purchases": data["purchases"]}),
        (MERGE_REVIEWS, {"reviews": data["reviews"]}),
    ]
    return statements


def _validate_demo_data(data: dict[str, Any]) -> None:
    """Make sure every purchase/review refers to a known customer and product."""
    customers = set(data["customers"])
    products = {p["name"] for p in data["products"]}
    for kind in ("purchases", "reviews"):
        for item in data[kind]:
            if item["customer"] not in customers:
                raise ValueError(f"{kind}: unknown customer {item['customer']!r}")
            if item["product"] not in products:
                raise ValueError(f"{kind}: unknown product {item['product']!r}")


def records_to_rows(records: list[Any]) -> list[dict[str, Any]]:
    """Convert neo4j Record objects (or dicts) into plain dictionaries."""
    return [dict(record) for record in records]


# ------------------------------------------------------------- connection
class KnowledgeGraphError(Exception):
    """Base error. str(error) is safe to show (no passwords)."""


class Neo4jNotConfiguredError(KnowledgeGraphError):
    """Required environment variables are missing."""


class Neo4jConnectionError(KnowledgeGraphError):
    """Server unreachable, wrong credentials, or other database error."""


def _safe_message(message: str, settings: Neo4jSettings) -> str:
    """Remove the password from a message, just in case."""
    if settings.password:
        message = message.replace(settings.password, "***")
    return message


def _translate_neo4j_error(error: Exception, settings: Neo4jSettings) -> KnowledgeGraphError:
    """Turn driver exceptions into short, friendly, credential-free errors."""
    from neo4j import exceptions as neo4j_errors

    if isinstance(error, neo4j_errors.AuthError):
        return Neo4jConnectionError(
            "Neo4j rejected the username or password. Check NEO4J_USERNAME and NEO4J_PASSWORD in .env."
        )
    if isinstance(error, (neo4j_errors.ServiceUnavailable, neo4j_errors.SessionExpired)):
        return Neo4jConnectionError(
            "Cannot reach the Neo4j server. Is it running, and is NEO4J_URI correct?"
        )
    if isinstance(error, (neo4j_errors.ConfigurationError, ValueError)):
        return Neo4jConnectionError(
            "Neo4j configuration is invalid (check the NEO4J_URI format, e.g. neo4j://localhost:7687)."
        )
    if isinstance(error, neo4j_errors.Neo4jError):
        code = getattr(error, "code", None) or "unknown"
        if "DatabaseNotFound" in str(code):
            return Neo4jConnectionError(
                f"Database '{settings.database}' does not exist. Check NEO4J_DATABASE."
            )
        detail = _safe_message(str(getattr(error, "message", "") or ""), settings)[:200]
        return Neo4jConnectionError(f"Neo4j error ({code}): {detail}")
    return Neo4jConnectionError(f"Unexpected Neo4j error: {type(error).__name__}")


class KnowledgeGraph:
    """Small wrapper around the Neo4j driver.

    Use it with `with`, so the driver is always closed:

        with KnowledgeGraph() as graph:
            graph.initialize_demo_graph()
            rows = graph.find_negative_reviewer_purchases()

    `driver_factory` lets tests pass a fake driver instead of a real one.
    """

    def __init__(
        self,
        settings: Neo4jSettings | None = None,
        driver_factory: Callable[..., Any] | None = None,
    ):
        self.settings = settings or get_neo4j_settings()
        self._driver_factory = driver_factory
        self._driver: Any = None

    # -- lifecycle --------------------------------------------------------
    def connect(self) -> None:
        """Open the driver and check that the server answers."""
        if not self.settings.is_configured():
            raise Neo4jNotConfiguredError(
                "Neo4j is not configured. Missing: "
                + ", ".join(self.settings.missing_fields())
                + ". Add them to your .env file (see .env.example)."
            )
        if self._driver is not None:
            return
        factory = self._driver_factory
        if factory is None:
            from neo4j import GraphDatabase

            factory = GraphDatabase.driver
        try:
            self._driver = factory(
                self.settings.uri, auth=(self.settings.username, self.settings.password)
            )
            self._driver.verify_connectivity()
        except Exception as error:  # noqa: BLE001 - translated into a safe error
            self.close()
            raise _translate_neo4j_error(error, self.settings) from None

    def close(self) -> None:
        """Close the driver (safe to call more than once)."""
        if self._driver is not None:
            try:
                self._driver.close()
            finally:
                self._driver = None

    def __enter__(self) -> "KnowledgeGraph":
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- queries ----------------------------------------------------------
    def _run(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Run one Cypher statement and return rows as dictionaries."""
        self.connect()
        try:
            result = self._driver.execute_query(
                query, parameters or {}, database_=self.settings.database
            )
        except Exception as error:  # noqa: BLE001
            raise _translate_neo4j_error(error, self.settings) from None
        return records_to_rows(result.records)

    def initialize_demo_graph(self, data: dict[str, Any] = DEMO_DATA) -> int:
        """Create (or re-create without duplicates) the synthetic demo graph.

        Returns the number of statements executed.
        """
        statements = build_setup_statements(data)
        for query, parameters in statements:
            self._run(query, parameters)
        return len(statements)

    def find_negative_reviewer_purchases(self) -> list[dict[str, Any]]:
        """Run the assignment query against Neo4j and return the real rows."""
        return self._run(NEGATIVE_REVIEW_PURCHASES_QUERY)

    def count_nodes_by_label(self) -> list[dict[str, Any]]:
        """How many nodes of each type exist (helps check for duplicates)."""
        return self._run(
            "MATCH (n) WHERE n:Customer OR n:Product OR n:Category OR n:Review "
            "RETURN labels(n)[0] AS Label, count(n) AS Count ORDER BY Label"
        )


def check_connection(settings: Neo4jSettings | None = None, driver_factory=None) -> dict[str, Any]:
    """Return {"configured", "connected", "message"} - never raises, never shows secrets."""
    settings = settings or get_neo4j_settings()
    if not settings.is_configured():
        return {
            "configured": False, "connected": False,
            "message": "Not configured. Missing: " + ", ".join(settings.missing_fields()),
        }
    graph = KnowledgeGraph(settings, driver_factory)
    try:
        graph.connect()
        return {"configured": True, "connected": True,
                "message": f"Connected to database '{settings.database}'."}
    except KnowledgeGraphError as error:
        return {"configured": True, "connected": False, "message": str(error)}
    finally:
        graph.close()


if __name__ == "__main__":
    status = check_connection()
    print("Neo4j status:", status["message"])
    if status["connected"]:
        with KnowledgeGraph() as kg:
            kg.initialize_demo_graph()
            for row in kg.find_negative_reviewer_purchases():
                print(f"{row['Customer']} | {row['Product']}")
