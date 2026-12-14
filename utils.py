"""Shared helpers: number formatting and consistent Plotly chart styling.

Keeping chart styling here means every chart in the dashboard looks the same
and app.py stays focused on layout.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Colors (one series per chart, so one hue is enough; text never uses it).
PRIMARY_COLOR = "#257de0"
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e8e8e8"
SURFACE_COLOR = "#ffffff"
# Single-hue sequential scale (light -> dark blue) for heatmaps.
SEQUENTIAL_BLUES = [[0.0, "#f2f7fd"], [0.5, "#86b6ee"], [1.0, "#1b5fae"]]


def format_currency(value: float) -> str:
    """230 -> '$230.00'."""
    return f"${value:,.2f}"


def _base_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    """Apply the shared clean, light styling."""
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": TEXT_COLOR}, "x": 0, "xanchor": "left"},
        height=height,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        paper_bgcolor=SURFACE_COLOR,
        plot_bgcolor=SURFACE_COLOR,
        font={"family": "Inter, Segoe UI, sans-serif", "color": MUTED_TEXT_COLOR, "size": 13},
        showlegend=False,
        hoverlabel={"bgcolor": "white", "font_color": TEXT_COLOR},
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
            marker={"color": PRIMARY_COLOR},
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
            colorscale=SEQUENTIAL_BLUES,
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
