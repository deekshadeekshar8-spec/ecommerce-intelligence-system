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

from html import escape

from config import (
    CURRENCY_SYMBOL,
    EVALUATION_LABEL_ORDER,
    get_gemini_api_key,
    get_gemini_model,
    get_neo4j_settings,
)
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
from utils import (
    bar_chart,
    category_color_map,
    confusion_matrix_heatmap,
    donut_chart,
    format_currency,
)

APP_TITLE = "AI-Powered E-Commerce Intelligence System"

# Sidebar pages: name -> icon. "Overview" is the landing page; the other
# four are the assignment's four main sections.
PAGES: dict[str, str] = {
    "Overview": "🏠",
    "Sales Analytics": "📊",
    "Sentiment Analysis": "💬",
    "Model Evaluation": "🎯",
    "Knowledge Graph": "🕸️",
}

st.set_page_config(page_title=APP_TITLE, page_icon="🛒", layout="wide")

# ------------------------------------------------------------------ styling
# Colors: soft pink (#fdecf3) and mint (#eaf6ef) card backgrounds, deep pink
# accent. The base theme lives in .streamlit/config.toml.
st.markdown(
    """
    <style>
      .block-container { padding-top: 3.5rem; max-width: 1280px; }
      h1, h2, h3, h4 { color: #1f2340; }

      /* ---- sidebar ---- */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fff5f9 0%, #fdf0f5 60%, #f1f9f4 100%);
        border-right: 1px solid #f6e3eb;
      }
      .brand { text-align: center; padding: 8px 0 22px 0; }
      .brand .logo { font-size: 54px; line-height: 1; }
      .brand .name { font-size: 21px; font-weight: 700; color: #1f2340; line-height: 1.3; margin-top: 8px; }
      section[data-testid="stSidebar"] [data-testid="stRadio"],
      section[data-testid="stSidebar"] [data-testid="stRadio"] > div { width: 100%; }
      section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; width: 100%; }
      section[data-testid="stSidebar"] div[role="radiogroup"] > div { width: 100%; }
      section[data-testid="stSidebar"] [data-testid="stRadioOption"] {
        width: 100%; padding: 13px 18px; border-radius: 14px; margin: 0; transition: background .15s;
      }
      /* hide the round radio dot - the whole row acts as the menu item */
      section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
      section[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-size: 17px !important; color: #2b2f45; }
      section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: #fde6ef; }
      section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) { background: #fbdbe8; }
      section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p { color: #d6457c; font-weight: 600; }
      .sidebar-note {
        margin-top: 36px; padding: 22px 14px; border-radius: 18px; text-align: center;
        background: #eef8f2; color: #2b2f45; font-size: 15px; line-height: 1.5;
      }

      /* ---- page header ---- */
      .hero-title { font-size: 40px !important; font-weight: 800; color: #1f2340; line-height: 1.15; margin: 0; }
      .hero-sub { font-size: 20px !important; color: #5b5f73; margin: 6px 0 0 0; }
      .page-title { font-size: 30px; font-weight: 800; color: #1f2340; margin: 0 0 4px 0; }
      .page-sub { color: #6b6f80; margin-bottom: 18px; }
      .status-pill {
        display: inline-flex; align-items: center; gap: 8px; padding: 9px 16px;
        border-radius: 999px; background: #eef8f2; color: #2b2f45; font-size: 14px;
        float: right; margin-top: 8px;
      }
      .status-pill.partial { background: #fff6e6; }
      .status-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

      /* ---- KPI cards ---- */
      .kpi { border-radius: 20px; padding: 22px 22px 18px 22px; height: 100%; }
      .kpi-pink { background: #fdecf3; }
      .kpi-green { background: #eaf6ef; }
      .kpi-top { display: flex; align-items: center; gap: 16px; }
      .kpi-icon {
        width: 58px; height: 58px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; font-size: 28px; color: #fff; flex-shrink: 0;
      }
      .kpi-pink .kpi-icon { background: #f27aa6; }
      .kpi-green .kpi-icon { background: #3aa874; }
      .kpi-value { font-size: 34px; font-weight: 800; color: #1f2340; line-height: 1.1; }
      .kpi-label { font-size: 15px; color: #3b3f55; }
      .kpi-note { margin-top: 14px; font-size: 13px; color: #6b6f80; }

      /* ---- white content cards (containers with a key) ---- */
      .st-key-card_revenue, .st-key-card_top, .st-key-card_nav {
        background: #ffffff; border: 1px solid #f3e6ec; border-radius: 20px; padding: 22px 26px;
      }
      .card-title { font-size: 21px; font-weight: 700; color: #1f2340; margin-bottom: 6px; }
      .legend-row { display: flex; align-items: center; gap: 12px; font-size: 17px; padding: 9px 0; color: #1f2340; }
      .legend-dot { width: 16px; height: 16px; border-radius: 50%; flex-shrink: 0; }
      .legend-value { margin-left: auto; font-variant-numeric: tabular-nums; }
      .rank-row {
        display: flex; align-items: center; gap: 18px; padding: 12px 16px; margin: 10px 0;
        border-radius: 999px; background: #fbf7f9; font-size: 17px; color: #1f2340;
      }
      .rank-badge {
        width: 38px; height: 38px; border-radius: 50%; background: #fde6ef; color: #d6457c;
        display: flex; align-items: center; justify-content: center; font-weight: 700;
      }
      .rank-units { margin-left: auto; }

      /* ---- quick navigation buttons ---- */
      [class*="st-key-qn_"] button {
        height: 86px; border-radius: 18px; border: none; justify-content: flex-start;
        padding-left: 24px; font-size: 18px; color: #1f2340;
      }
      [class*="st-key-qn_"] button p { font-size: 18px; }
      .st-key-qn_0 button, .st-key-qn_2 button { background: #fdecf3; }
      .st-key-qn_1 button, .st-key-qn_3 button { background: #eaf6ef; }
      [class*="st-key-qn_"] button:hover { filter: brightness(0.97); color: #d6457c; }

      /* ---- existing widgets restyled ---- */
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #f3e6ec; border-radius: 16px; padding: 14px 16px;
      }
      .result-card {
        border: 1px solid #f3e6ec; border-radius: 16px; padding: 16px 18px;
        background: #ffffff; margin-bottom: 0.75rem;
      }
      .result-card .tag {
        display: inline-block; font-size: 12px; font-weight: 600; padding: 2px 10px;
        border-radius: 999px; margin-bottom: 8px;
      }
      .tag-live { background: #fde6ef; color: #b8305f; }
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


def go_to(page: str) -> None:
    """Button callback: switch the sidebar selection to another page."""
    st.session_state["page"] = page


def page_header(page: str, subtitle: str) -> None:
    """Title block used on the four section pages."""
    st.markdown(
        f"<div class='page-title'>{PAGES[page]} {escape(page)}</div>"
        f"<div class='page-sub'>{escape(subtitle)}</div>",
        unsafe_allow_html=True,
    )


def service_status_pill() -> str:
    """HTML for the header pill. Reports CONFIGURATION only, not connectivity:
    a key being set does not prove Gemini answers, so we never say "online"."""
    gemini = "set" if get_gemini_api_key() else "missing"
    neo4j = "configured" if get_neo4j_settings().is_configured() else "not configured"
    all_ok = gemini == "set" and neo4j == "configured"
    dot = "#2fa36b" if all_ok else "#e0a100"
    css = "status-pill" if all_ok else "status-pill partial"
    return (
        f"<div class='{css}'><span class='status-dot' style='background:{dot}'></span>"
        f"Gemini key: {gemini} · Neo4j: {neo4j}</div>"
    )


def kpi_card(theme: str, icon: str, value: str, label: str, note: str) -> str:
    return (
        f"<div class='kpi kpi-{theme}'><div class='kpi-top'><div class='kpi-icon'>{icon}</div>"
        f"<div><div class='kpi-value'>{escape(value)}</div><div class='kpi-label'>{escape(label)}</div></div></div>"
        f"<div class='kpi-note'>{escape(note)}</div></div>"
    )


# ================================================================ OVERVIEW
def render_overview() -> None:
    head_left, head_right = st.columns([3, 2])
    with head_left:
        st.markdown(
            f"<div class='hero-title'>{APP_TITLE}</div><div class='hero-sub'>Analyze. Understand. Grow.</div>",
            unsafe_allow_html=True,
        )
    with head_right:
        st.markdown(service_status_pill(), unsafe_allow_html=True)
    st.write("")

    try:
        orders, _warnings = cached_sales_data()
    except (DataValidationError, FileNotFoundError) as error:
        st.error(f"Sales data could not be loaded: {error}")
        return
    reviews = cached_reviews()
    summary = calculate_summary(orders)
    baseline = evaluate_baseline(reviews)
    by_category = revenue_by_category(orders)
    top_two = top_products(orders, n=2)

    # ---- KPI cards (every value is calculated, notes say where it comes from)
    cards = [
        ("pink", CURRENCY_SYMBOL, format_currency(summary["total_revenue"]), "Total Revenue",
         f"{summary['total_quantity']} units sold"),
        ("green", "🛍️", str(summary["total_orders"]), "Total Orders", "from data/orders.csv"),
        ("pink", "⭐", str(len(reviews)), "Reviews", "from data/reviews.csv"),
        ("green", "🎯", f"{baseline.accuracy:.0%}", "Baseline Accuracy",
         f"{baseline.correct_count} of {baseline.total} supplied predictions correct"),
    ]
    for column, card in zip(st.columns(4), cards):
        column.markdown(kpi_card(*card), unsafe_allow_html=True)
    st.write("")

    # ---- revenue donut + top products
    left, right = st.columns([1.1, 1])
    with left, st.container(key="card_revenue"):
        st.markdown("<div class='card-title'>📊 Revenue by Category</div>", unsafe_allow_html=True)
        chart_col, legend_col = st.columns([1, 1.15], vertical_alignment="center")
        total = summary["total_revenue"]
        with chart_col:
            st.plotly_chart(
                donut_chart(by_category, "category", "revenue",
                            f"<b>{format_currency(total)}</b><br>Total"),
                width="stretch", config={"displayModeBar": False},
            )
        with legend_col:
            colors = category_color_map(list(by_category["category"]))
            rows = "".join(
                f"<div class='legend-row'><span class='legend-dot' style='background:{colors[row.category]}'></span>"
                f"{escape(row.category)}<span class='legend-value'>{format_currency(row.revenue)} "
                f"({row.revenue / total:.1%})</span></div>"
                for row in by_category.sort_values("category").itertuples()
            )
            st.markdown(rows, unsafe_allow_html=True)
    with right, st.container(key="card_top"):
        st.markdown("<div class='card-title'>🏆 Top Products by Quantity</div>", unsafe_allow_html=True)
        rows = "".join(
            f"<div class='rank-row'><span class='rank-badge'>{rank}</span>{escape(row.product)}"
            f"<span class='rank-units'>{int(row.qty)} units</span></div>"
            for rank, row in enumerate(top_two.itertuples(), start=1)
        )
        st.markdown(rows, unsafe_allow_html=True)
        st.caption("Calculated after cleaning: 'wireless mouse' and 'Wireless Mouse' count as one product.")
    st.write("")

    # ---- quick navigation
    with st.container(key="card_nav"):
        st.markdown("<div class='card-title'>💡 Quick Navigation</div>", unsafe_allow_html=True)
        for index, (column, page) in enumerate(zip(st.columns(4), list(PAGES)[1:])):
            with column, st.container(key=f"qn_{index}"):
                st.button(f"{PAGES[page]}  {page}  →", on_click=go_to, args=(page,), width="stretch")


# ======================================================= 1. SALES ANALYTICS
def render_sales_tab() -> None:
    page_header("Sales Analytics", "Source: data/orders.csv (5 orders). Every number below is calculated from the file.")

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
                      f"Revenue ({CURRENCY_SYMBOL})", ",.0f", prefix=CURRENCY_SYMBOL),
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
        top_table = top_two.rename(columns={"product": "Product", "qty": "Units sold", "revenue": f"Revenue ({CURRENCY_SYMBOL})"})
        top_table.insert(0, "Rank", range(1, len(top_table) + 1))
        st.dataframe(top_table, hide_index=True, width="stretch")
    with right:
        st.markdown("**Revenue by category**")
        st.dataframe(
            by_category.rename(columns={"category": "Category", "revenue": f"Revenue ({CURRENCY_SYMBOL})"}),
            hide_index=True, width="stretch",
        )

    st.markdown("#### Cleaned order data")
    st.dataframe(
        orders[["order_id", "product", "category", "category_source", "qty", "unit_price", "revenue"]].rename(
            columns={
                "order_id": "Order", "product": "Product", "category": "Category",
                "category_source": "Category source", "qty": "Qty",
                "unit_price": f"Unit price ({CURRENCY_SYMBOL})", "revenue": f"Revenue ({CURRENCY_SYMBOL})",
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
    page_header("Sentiment Analysis", "Classify product reviews as Positive, Negative, Neutral or Mixed with Google Gemini.")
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
        "Model Evaluation page."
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
    page_header("Model Evaluation", "How accurate were the supplied predictions? Calculated with scikit-learn.")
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
            "the Sentiment Analysis page. Until then, no claim is made about Gemini's accuracy."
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
    page_header("Knowledge Graph", "Customers, products, categories and reviews as a Neo4j graph.")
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
RENDERERS = {
    "Overview": render_overview,
    "Sales Analytics": render_sales_tab,
    "Sentiment Analysis": render_sentiment_tab,
    "Model Evaluation": render_evaluation_tab,
    "Knowledge Graph": render_graph_tab,
}

with st.sidebar:
    st.markdown(
        "<div class='brand'><div class='logo'>🛒</div>"
        "<div class='name'>E-Commerce<br>Intelligence</div></div>",
        unsafe_allow_html=True,
    )
    selected_page = st.radio(
        "Navigation", list(PAGES), key="page",
        format_func=lambda name: f"{PAGES[name]}   {name}",
        label_visibility="collapsed",
    )
    st.markdown(
        "<div class='sidebar-note'>🌱<br>Smarter Insights.<br>Better Decisions.</div>",
        unsafe_allow_html=True,
    )

# Each page is isolated: an unexpected error is shown on that page only and
# never stops the sidebar or the other pages from working.
try:
    RENDERERS[selected_page]()
except Exception as error:  # noqa: BLE001 - last-resort guard for the UI
    st.error(f"This section hit an unexpected error: {type(error).__name__}: {error}")
