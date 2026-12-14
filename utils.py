"""Shared helpers: number formatting and consistent Plotly chart styling.

Keeping colors and chart styling here means every chart in the dashboard
looks the same and app.py stays focused on layout.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config import CURRENCY_SYMBOL

# ------------------------------------------------------------------ palette
# Soft pink / green theme. The three category colors were checked with a
# color-blindness validator (they stay distinguishable for red-green color
# blindness because they differ in lightness, not only in hue).
PINK = "#f57fab"          # category slot 1
GREEN = "#177a48"         # category slot 2
VIOLET = "#8c6be0"        # category slot 3
OTHER_GRAY = "#9aa0a6"    # anything beyond 3 categories / "Unknown"
ACCENT = "#d6457c"        # deeper pink for single-series bars and highlights
CATEGORY_COLORS = [PINK, GREEN, VIOLET]

TEXT_COLOR = "#1f2340"
MUTED_TEXT_COLOR = "#6b6f80"
GRID_COLOR = "#f0e8ec"
SURFACE_COLOR = "#ffffff"
# Single-hue sequential scale (light -> dark pink) for heatmaps.
SEQUENTIAL_PINKS = [[0.0, "#fdf1f6"], [0.5, "#f39bbd"], [1.0, "#b8305f"]]


def format_currency(value: float) -> str:
    """230 -> '₹230', 12.5 -> '₹12.50' (symbol set in config.py)."""
    if float(value).is_integer():
        return f"{CURRENCY_SYMBOL}{value:,.0f}"
    return f"{CURRENCY_SYMBOL}{value:,.2f}"


def category_color_map(categories: list[str]) -> dict[str, str]:
    """Give each category a FIXED color based on its alphabetical position.

    Colors follow the category name, not its rank, so 'Electronics' keeps its
    color even if its revenue changes. 'Unknown' and extras are gray.
    """
    named = sorted(c for c in set(categories) if c != "Unknown")
    colors = {name: (CATEGORY_COLORS[i] if i < len(CATEGORY_COLORS) else OTHER_GRAY)
              for i, name in enumerate(named)}
    colors["Unknown"] = OTHER_GRAY
    return colors


def _base_layout(fig: go.Figure, title: str | None, height: int = 340) -> go.Figure:
    """Apply the shared clean, light styling."""
    fig.update_layout(
        title=({"text": title, "font": {"size": 16, "color": TEXT_COLOR}, "x": 0, "xanchor": "left"}
               if title else None),
        height=height,
        margin={"l": 10, "r": 10, "t": 50 if title else 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Poppins, Segoe UI, sans-serif", "color": MUTED_TEXT_COLOR, "size": 13},
        showlegend=False,
        hoverlabel={"bgcolor": "white", "font_color": TEXT_COLOR},
    )
    return fig


def donut_chart(df: pd.DataFrame, label_column: str, value_column: str, center_text: str) -> go.Figure:
    """Donut chart with the total written in the middle (part-to-whole)."""
    colors = category_color_map(list(df[label_column]))
    fig = go.Figure(
        go.Pie(
            labels=df[label_column],
            values=df[value_column],
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker={"colors": [colors[c] for c in df[label_column]],
                    "line": {"color": SURFACE_COLOR, "width": 2}},  # 2px gap between slices
            textinfo="none",
            hovertemplate=f"<b>%{{label}}</b><br>{CURRENCY_SYMBOL}%{{value:,.0f}} (%{{percent}})<extra></extra>",
        )
    )
    _base_layout(fig, None, height=260)
    fig.update_layout(
        annotations=[{"text": center_text, "showarrow": False,
                      "font": {"size": 18, "color": TEXT_COLOR}}],
    )
    return fig


def bar_chart(
    df: pd.DataFrame,
    category_column: str,
    value_column: str,
    title: str,
    value_label: str,
    value_format: str = ",.0f",
    prefix: str = "",
) -> go.Figure:
    """Horizontal bar chart, largest bar on top, value printed at bar end."""
    ordered = df.sort_values(value_column, ascending=True)  # plotly draws bottom-up
    fig = go.Figure(
        go.Bar(
            x=ordered[value_column],
            y=ordered[category_column],
            orientation="h",
            marker={"color": ACCENT},
            text=[f"{prefix}{v:{value_format}}" for v in ordered[value_column]],
            textposition="outside",
            textfont={"color": TEXT_COLOR},
            cliponaxis=False,
            hovertemplate=f"<b>%{{y}}</b><br>{value_label}: {prefix}%{{x:{value_format}}}<extra></extra>",
        )
    )
    _base_layout(fig, title, height=90 + 60 * len(ordered))
    fig.update_layout(barcornerradius=4, bargap=0.35)
    fig.update_xaxes(
        title_text=value_label, gridcolor=GRID_COLOR, zeroline=False,
        range=[0, float(ordered[value_column].max()) * 1.18],  # room for labels
    )
    fig.update_yaxes(title_text=None, tickfont={"color": TEXT_COLOR})
    return fig


def confusion_matrix_heatmap(matrix: pd.DataFrame, title: str) -> go.Figure:
    """Heatmap of a confusion matrix (rows = reference, columns = predicted)."""
    values = matrix.to_numpy()
    max_value = max(int(values.max()), 1)
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale=SEQUENTIAL_PINKS,
            zmin=0,
            zmax=max_value,
            xgap=2,
            ygap=2,
            showscale=False,
            text=values,
            texttemplate="%{text}",
            textfont={"size": 16},
            hovertemplate="Reference: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Count: %{z}<extra></extra>",
        )
    )
    _base_layout(fig, title, height=380)
    fig.update_xaxes(title_text="Predicted label", side="bottom", tickfont={"color": TEXT_COLOR})
    # Reverse y so the first label (Mixed) is at the top, like a printed table.
    fig.update_yaxes(title_text="Reference label", autorange="reversed", tickfont={"color": TEXT_COLOR})
    return fig
