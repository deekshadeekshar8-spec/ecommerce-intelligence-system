"""AI-Powered E-Commerce Intelligence System - Streamlit dashboard.

Run with:  streamlit run app.py

This file only handles the USER INTERFACE. All calculations live in the
other modules (data_cleaning, sentiment_analysis, evaluation,
knowledge_graph), so they can be tested without Streamlit.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from config import EVALUATION_LABEL_ORDER, get_gemini_api_key, get_gemini_model, get_neo4j_settings
from data_cleaning import (
    SOURCE_INFERRED,
    DataValidationError,
    calculate_summary,
    prepare_sales_data,
    quantity_by_product,
    revenue_by_category,
    top_products,
)
from evaluation import (
    SMALL_SAMPLE_WARNING,
    evaluate_baseline,
    evaluate_predictions,
    incorrect_predictions,
    load_reviews,
    prediction_details,
)
from knowledge_graph import (
    DEMO_DATA,
    NEGATIVE_REVIEW_PURCHASES_QUERY,
    QUERY_EXPLANATION,
    KnowledgeGraph,
    KnowledgeGraphError,
    check_connection,
)
from sentiment_analysis import SentimentAnalysisError, analyze_batch, analyze_sentiment
from utils import bar_chart, confusion_matrix_heatmap, format_currency

APP_TITLE = "AI-Powered E-Commerce Intelligence System"

st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

# A little CSS for card-like metric tiles. Everything else uses the theme
# defined in .streamlit/config.toml.
st.markdown(
    """
    <style>
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e6e8eb; border-radius: 10px;
        padding: 14px 16px;
      }
      .block-container { padding-top: 2rem; max-width: 1200px; }
      .result-card {
        border: 1px solid #e6e8eb; border-radius: 10px; padding: 16px 18px;
        background: #ffffff; margin-bottom: 0.75rem;
      }
      .result-card .tag {
        display: inline-block; font-size: 12px; font-weight: 600; padding: 2px 8px;
        border-radius: 999px; margin-bottom: 8px;
      }
      .tag-live { background: #e7f0fc; color: #1b5fae; }
      .tag-supplied { background: #f1f1f1; color: #444444; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------- helpers
@st.cache_data
def cached_sales_data():
    """Load + clean orders once per session (re-run if the CSV changes)."""
    return prepare_sales_data()


@st.cache_data
def cached_reviews() -> pd.DataFrame:
    return load_reviews()


def result_card(tag: str, tag_class: str, sentiment: str, explanation: str | None = None) -> None:
    """Small bordered card showing one prediction and where it came from."""
    from html import escape

    body = f"<div style='font-size:22px;font-weight:600;color:#191919'>{escape(sentiment)}</div>"
    if explanation:
        body += f"<div style='color:#444;margin-top:6px'>{escape(explanation)}</div>"
    st.markdown(
        f"<div class='result-card'><span class='tag {tag_class}'>{escape(tag)}</span>{body}</div>",
        unsafe_allow_html=True,
    )


# ======================================================= 1. SALES ANALYTICS
def render_sales_tab() -> None:
    st.subheader("Sales Analytics")
    st.caption("Source: data/orders.csv (5 orders). Every number below is calculated from the file.")

    try:
        orders, warnings = cached_sales_data()
    except DataValidationError as error:
        st.error("The orders file has problems, so analytics cannot run:")
        for problem in error.problems:
            st.markdown(f"- {problem}")
        return
    except FileNotFoundError as error:
        st.error(str(error))
        return

    summary = calculate_summary(orders)
    by_category = revenue_by_category(orders)
    by_product = quantity_by_product(orders)
    top_two = top_products(orders, n=2)

    # Headline numbers (the "simple sales summary").
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total revenue", format_currency(summary["total_revenue"]))
    c2.metric("Total orders", summary["total_orders"])
    c3.metric("Units sold", summary["total_quantity"])
    c4.metric("Best seller", f"{top_two.iloc[0]['product']} ({int(top_two.iloc[0]['qty'])})")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            bar_chart(by_category, "category", "revenue", "Revenue by category",
                      "Revenue ($)", ",.2f", prefix="$"),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            bar_chart(by_product, "product", "qty", "Units sold by product", "Units sold"),
            width="stretch",
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Top two products by quantity**")
        top_table = top_two.rename(columns={"product": "Product", "qty": "Units sold", "revenue": "Revenue ($)"})
        top_table.insert(0, "Rank", range(1, len(top_table) + 1))
        st.dataframe(top_table, hide_index=True, width="stretch")
    with right:
        st.markdown("**Revenue by category**")
        st.dataframe(
            by_category.rename(columns={"category": "Category", "revenue": "Revenue ($)"}),
            hide_index=True, width="stretch",
        )

    st.markdown("#### Cleaned order data")
    st.dataframe(
        orders[["order_id", "product", "category", "category_source", "qty", "unit_price", "revenue"]].rename(
            columns={
                "order_id": "Order", "product": "Product", "category": "Category",
                "category_source": "Category source", "qty": "Qty",
                "unit_price": "Unit price ($)", "revenue": "Revenue ($)",
            }
        ),
        hide_index=True, width="stretch",
    )

    st.markdown("#### Missing category handling")
    inferred = orders[orders["category_source"] == SOURCE_INFERRED]
    for row in inferred.itertuples():
        st.info(f"**Order {row.order_id} ({row.product}):** {row.review_note}")
    flagged = orders[orders["needs_review"]]
    for row in flagged.itertuples():
        st.warning(f"**Order {row.order_id} needs review:** {row.review_note}")
    st.caption(
        "Rule used: a missing category is filled only if every other order of the same product "
        "with a known category agrees. Otherwise the category becomes 'Unknown' and the row is "
        "flagged. Cleaning also trims spaces and uses Title Case, which is why "
        "'wireless mouse' and 'Wireless Mouse' are counted as one product."
    )
    if warnings:
        with st.expander("Validation notes from the raw file"):
            for warning in warnings:
                st.markdown(f"- {warning}")


# ================================================= 2. AI SENTIMENT ANALYSIS
def render_sentiment_tab() -> None:
    st.subheader("AI Sentiment Analysis (Google Gemini)")
    reviews = cached_reviews()

    if get_gemini_api_key():
        st.success(f"Gemini API key detected (hidden). Model: `{get_gemini_model()}`")
    else:
        st.warning(
            "No Gemini API key configured, so live analysis is unavailable. "
            "Copy `.env.example` to `.env`, set `GEMINI_API_KEY`, then restart the app. "
            "Nothing is faked: without a key you will see an error instead of a result."
        )

    st.markdown("#### Sample reviews")
    st.dataframe(
        reviews.rename(columns={
            "review_id": "ID", "review_text": "Review",
            "reference_label": "Reference label",
            "supplied_llm_prediction": "Supplied example prediction (not from Gemini)",
        }),
        hide_index=True, width="stretch",
    )

    st.markdown("#### Analyze one review")
    mode = st.radio("Input", ["Choose a sample review", "Type my own review"], horizontal=True)
    selected_row = None
    if mode == "Choose a sample review":
        options = list(reviews["review_id"])
        review_id = st.selectbox(
            "Review", options,
            format_func=lambda rid: f"{rid}: {reviews.set_index('review_id').loc[rid, 'review_text']}",
        )
        selected_row = reviews.set_index("review_id").loc[review_id]
        review_text = selected_row["review_text"]
    else:
        review_id = "custom"
        review_text = st.text_area("Your review", max_chars=5000, placeholder="e.g. Good sound, but the strap broke.")

    if st.button("Analyze Review", type="primary"):
        if not str(review_text or "").strip():
            st.error("Please enter some review text first.")
        else:
            with st.spinner("Asking Gemini..."):
                try:
                    result = analyze_sentiment(review_text)
                    st.session_state.setdefault("live_results", {})[review_id] = {
                        "text": review_text, "result": result,
                        "time": datetime.now().strftime("%H:%M:%S"),
                    }
                except SentimentAnalysisError as error:
                    st.error(f"Gemini analysis failed: {error}")

    stored = st.session_state.get("live_results", {}).get(review_id)
    if stored and stored["text"] == review_text:
        result = stored["result"]
        left, right = st.columns(2)
        with left:
            result_card(
                f"{result.source} · {result.model} · {stored['time']}", "tag-live",
                result.sentiment, result.explanation,
            )
        if selected_row is not None:
            with right:
                result_card(
                    "Supplied example prediction from reviews.csv (not Gemini)", "tag-supplied",
                    selected_row["supplied_llm_prediction"],
                    f"Reference label: {selected_row['reference_label']}",
                )

    st.markdown("#### Batch analysis")
    st.caption(
        "Sends the 4 sample reviews to Gemini one by one, pausing between calls and retrying "
        "after rate-limit errors. Results feed the separate 'Live Gemini evaluation' in the "
        "Model Evaluation tab."
    )
    if st.button("Analyze all sample reviews with Gemini"):
        with st.spinner("Analyzing 4 reviews (this takes a few seconds because of rate-limit pauses)..."):
            try:
                st.session_state["batch_results"] = analyze_batch(
                    zip(reviews["review_id"], reviews["review_text"])
                )
            except SentimentAnalysisError as error:
                st.error(f"Batch analysis could not start: {error}")

    batch = st.session_state.get("batch_results")
    if batch:
        table = pd.DataFrame(batch).merge(
            reviews[["review_id", "reference_label", "supplied_llm_prediction"]], on="review_id"
        )
        st.dataframe(
            table[["review_id", "status", "sentiment", "explanation", "supplied_llm_prediction",
                   "reference_label", "source", "error"]].rename(columns={
                "review_id": "ID", "status": "Status", "sentiment": "Live Gemini prediction",
                "explanation": "Gemini explanation",
                "supplied_llm_prediction": "Supplied prediction (not Gemini)",
                "reference_label": "Reference", "source": "Source", "error": "Error",
            }),
            hide_index=True, width="stretch",
        )


# ===================================================== 3. MODEL EVALUATION
def render_evaluation_tab() -> None:
    st.subheader("Model Evaluation (scikit-learn)")
    reviews = cached_reviews()

    st.markdown("### Baseline: supplied predictions vs reference labels")
    st.caption(
        "Uses the `supplied_llm_prediction` column from reviews.csv exactly as given. "
        "These predictions are never replaced by Gemini output."
    )
    baseline = evaluate_baseline(reviews)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{baseline.accuracy:.0%}")
    c2.metric("Correct", baseline.correct_count)
    c3.metric("Incorrect", baseline.incorrect_count)
    c4.metric("Total reviews", baseline.total)
    st.caption(f"Accuracy = correct / total = {baseline.correct_count} / {baseline.total} = {baseline.accuracy:.0%}")
    st.warning(SMALL_SAMPLE_WARNING)

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            confusion_matrix_heatmap(baseline.confusion_matrix, "Confusion matrix (baseline)"),
            width="stretch",
        )
        with st.expander("Confusion matrix as a table"):
            st.dataframe(baseline.confusion_matrix, width="stretch")
        st.caption(
            f"Label order: {', '.join(EVALUATION_LABEL_ORDER)}. Rows are the reference labels, "
            "columns the predictions. The diagonal holds the correct predictions."
        )
    with right:
        st.markdown("**Classification report**")
        st.dataframe(baseline.classification_report.round(2), width="stretch")
        st.caption("Precision 0 for Mixed and Neutral simply means those labels were never predicted.")

    st.markdown("#### All predictions")
    details = prediction_details(reviews)
    details["Correct?"] = details["is_correct"].map({True: "✅ Correct", False: "❌ Incorrect"})
    st.dataframe(
        details.drop(columns="is_correct").rename(columns={
            "review_id": "ID", "review_text": "Review", "reference_label": "Reference label",
            "prediction": "Supplied prediction",
        }),
        hide_index=True, width="stretch",
    )

    st.markdown("#### Why the incorrect predictions are wrong")
    for row in incorrect_predictions(reviews).itertuples():
        st.error(f"**{row.review_id}** - \"{row.review_text}\"  \n{row.why_incorrect}")

    # ---- separate live evaluation
    st.divider()
    st.markdown("### Separate evaluation: live Gemini predictions")
    batch = st.session_state.get("batch_results")
    if not batch:
        st.info(
            "No live Gemini predictions yet. Run **Analyze all sample reviews with Gemini** in "
            "the AI Sentiment Analysis tab. Until then, no claim is made about Gemini's accuracy."
        )
        return
    live = pd.DataFrame(batch)
    if not (live["status"] == "ok").all():
        failed = ", ".join(live.loc[live["status"] != "ok", "review_id"])
        st.warning(f"Live evaluation skipped: Gemini did not return results for {failed}. Re-run the batch.")
        return
    merged = reviews.merge(live[["review_id", "sentiment"]], on="review_id")
    live_eval = evaluate_predictions(merged["reference_label"], merged["sentiment"])
    st.caption(
        "Calculated from Gemini predictions generated in this session. This is a separate "
        "evaluation; the 50% baseline above is unchanged. With only 4 reviews, a difference "
        "does not prove that one model is better in general."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Live Gemini accuracy", f"{live_eval.accuracy:.0%}",
              delta=f"{(live_eval.accuracy - baseline.accuracy) * 100:+.0f} pts vs baseline")
    c2.metric("Correct", live_eval.correct_count)
    c3.metric("Incorrect", live_eval.incorrect_count)
    st.plotly_chart(
        confusion_matrix_heatmap(live_eval.confusion_matrix, "Confusion matrix (live Gemini)"),
        width="stretch",
    )


# ====================================================== 4. KNOWLEDGE GRAPH
SCHEMA_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#e7f0fc", color="#257de0", fontname="Helvetica"];
  edge [color="#666666", fontname="Helvetica", fontsize=10];
  Customer -> Product [label="PURCHASED"];
  Product -> Category [label="BELONGS_TO"];
  Customer -> Review [label="WROTE"];
  Review -> Product [label="ABOUT"];
}
"""


def render_graph_tab() -> None:
    st.subheader("Knowledge Graph (Neo4j)")
    st.warning(
        "**Synthetic demonstration data.** orders.csv and reviews.csv contain no customer IDs, so "
        "the customers (Rahul, Priya), their purchases and their reviews below are invented for "
        "demonstration only. They are not real transactions. Every node is stored with `synthetic: true`."
    )

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Graph structure**")
        st.graphviz_chart(SCHEMA_DOT)
    with right:
        st.markdown("**Demo purchases**")
        st.dataframe(pd.DataFrame(DEMO_DATA["purchases"]), hide_index=True, width="stretch")
        st.markdown("**Demo reviews**")
        st.dataframe(
            pd.DataFrame(DEMO_DATA["reviews"])[["customer", "product", "sentiment"]],
            hide_index=True, width="stretch",
        )

    # ---- connection status
    st.markdown("#### Connection")
    settings = get_neo4j_settings()
    if not settings.is_configured():
        st.error(
            "Neo4j is **not configured** (missing: " + ", ".join(settings.missing_fields()) + ").\n\n"
            "Setup: install Neo4j Desktop or create a free Neo4j Aura instance, then add "
            "`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE` to your `.env` "
            "file and restart the app. See the README for step-by-step help."
        )
    else:
        if st.button("Check connection"):
            with st.spinner("Contacting Neo4j..."):
                st.session_state["neo4j_status"] = check_connection(settings)
        status = st.session_state.get("neo4j_status")
        if status is None:
            st.info("Neo4j settings found. Click **Check connection** to test them (status not yet checked).")
        elif status["connected"]:
            st.success(status["message"])
        else:
            st.error(f"Not connected: {status['message']}")

    # ---- actions
    st.markdown("#### Actions")
    b1, b2 = st.columns(2)
    disabled = not settings.is_configured()
    if b1.button("Initialize demo graph", disabled=disabled, width="stretch"):
        try:
            with st.spinner("Writing synthetic demo data with MERGE..."):
                with KnowledgeGraph(settings) as graph:
                    count = graph.initialize_demo_graph()
                    st.session_state["graph_counts"] = graph.count_nodes_by_label()
            st.success(f"Demo graph ready ({count} Cypher statements executed). Re-running creates no duplicates.")
        except KnowledgeGraphError as error:
            st.error(f"Could not initialize the graph: {error}")
    if st.session_state.get("graph_counts"):
        st.caption("Node counts reported by Neo4j:")
        st.dataframe(pd.DataFrame(st.session_state["graph_counts"]), hide_index=True)

    if b2.button("Run negative-review query", disabled=disabled, type="primary", width="stretch"):
        try:
            with st.spinner("Running query on Neo4j..."):
                with KnowledgeGraph(settings) as graph:
                    rows = graph.find_negative_reviewer_purchases()
            st.session_state["graph_query"] = {"rows": rows, "time": datetime.now().strftime("%H:%M:%S")}
        except KnowledgeGraphError as error:
            st.error(f"Query failed: {error}")

    query_state = st.session_state.get("graph_query")
    if query_state:
        st.markdown(f"**Rows returned by Neo4j** (executed at {query_state['time']})")
        if query_state["rows"]:
            st.dataframe(pd.DataFrame(query_state["rows"]), hide_index=True, width="stretch")
        else:
            st.info("The query ran but returned 0 rows. Did you initialize the demo graph first?")

    # ---- the query, explained
    st.markdown("#### The query, line by line")
    st.code(NEGATIVE_REVIEW_PURCHASES_QUERY, language="cypher")
    for cypher_line, meaning in QUERY_EXPLANATION:
        st.markdown(f"- `{cypher_line}`  \n  {meaning}")
    st.caption(
        "In plain words: find customers who wrote a negative review, then list everything those "
        "customers bought. With the demo data you should expect Rahul | Wireless Mouse and "
        "Rahul | Yoga Mat - but the table above only ever shows what Neo4j actually returned."
    )


# ================================================================= layout
st.title(APP_TITLE)
st.caption("Sales analytics · Gemini sentiment analysis · scikit-learn evaluation · Neo4j knowledge graph")

tab_sales, tab_sentiment, tab_eval, tab_graph = st.tabs(
    ["📈 Sales Analytics", "🤖 AI Sentiment Analysis", "🎯 Model Evaluation", "🕸️ Knowledge Graph"]
)
# Each tab is isolated: an unexpected error in one tab is shown there and
# does not stop the other tabs from rendering.
for tab, render in (
    (tab_sales, render_sales_tab),
    (tab_sentiment, render_sentiment_tab),
    (tab_eval, render_evaluation_tab),
    (tab_graph, render_graph_tab),
):
    with tab:
        try:
            render()
        except Exception as error:  # noqa: BLE001 - last-resort guard for the UI
            st.error(f"This section hit an unexpected error: {type(error).__name__}: {error}")
