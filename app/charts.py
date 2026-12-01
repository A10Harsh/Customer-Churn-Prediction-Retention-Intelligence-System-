"""Plotly figures that preserve calibrated probability and raw-margin semantics."""

import plotly.graph_objects as go

INK = "#233247"
TEAL = "#167d86"
RISK = "#bb4a45"
GRID = "#e8edf2"


def _style(fig, *, height=340):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color=INK, size=12),
        margin=dict(l=25, r=20, t=35, b=35),
        height=height,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, automargin=True)
    return fig


def distribution(
    groups: list[dict], *, title: str, value_key: str = "customers", horizontal=False
):
    labels = [row["label"] for row in groups]
    values = [row[value_key] for row in groups]
    fig = go.Figure()
    if horizontal:
        fig.add_bar(y=labels, x=values, orientation="h", marker_color=TEAL)
        fig.update_yaxes(categoryorder="total ascending")
    else:
        fig.add_bar(x=labels, y=values, marker_color=TEAL)
    fig.update_layout(title=title)
    return _style(fig)


def risk_by_group(groups: list[dict], *, title: str):
    fig = go.Figure(
        go.Bar(
            x=[row["label"] for row in groups],
            y=[
                100 * row["high_risk"] / row["customers"] if row["customers"] else 0
                for row in groups
            ],
            customdata=[row["customers"] for row in groups],
            hovertemplate=(
                "%{x}<br>High-risk share: %{y:.1f}%<br>"
                "Scored customers: %{customdata}<extra></extra>"
            ),
            marker_color=RISK,
        )
    )
    fig.update_layout(title=title)
    fig.update_yaxes(
        title="High-risk share of scored customers", ticksuffix="%", range=[0, 100]
    )
    return _style(fig)


def probability_gauge(prediction: dict):
    value = float(prediction["churn_probability"])
    threshold = float(prediction["threshold"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": RISK if value >= threshold else TEAL},
                "bgcolor": "#edf2f5",
                "steps": [{"range": [0, threshold * 100], "color": "#dcefeb"}],
                "threshold": {
                    "line": {"color": INK, "width": 4},
                    "value": threshold * 100,
                },
            },
            title={"text": "Calibrated churn probability"},
        )
    )
    return _style(fig, height=300)


def shap_waterfall(explanation: dict):
    contributions = explanation["original_feature_contributions"]
    measures = ["absolute"] + ["relative"] * len(contributions) + ["total"]
    values = (
        [explanation["base_value"]]
        + [row["raw_margin_contribution"] for row in contributions]
        + [0]
    )
    labels = (
        ["Base margin"]
        + [row["feature"] for row in contributions]
        + ["Raw model margin"]
    )
    hover = (
        [f"Base raw margin: {explanation['base_value']:.3f}"]
        + [
            f"Raw margin contribution: {row['raw_margin_contribution']:+.3f}"
            for row in contributions
        ]
        + [f"Final raw margin: {explanation['raw_prediction_margin']:.3f}"]
    )
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            customdata=hover,
            increasing={"marker": {"color": RISK}},
            decreasing={"marker": {"color": TEAL}},
            totals={"marker": {"color": INK}},
            connector={"line": {"color": GRID}},
            hovertemplate="%{x}<br>%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(title="How original features shift the raw model margin")
    fig.update_xaxes(tickangle=-45)
    fig.update_yaxes(title="Raw XGBoost log-odds margin")
    return _style(fig, height=480)


def shap_ranking(explanation: dict):
    contributions = sorted(
        explanation["original_feature_contributions"],
        key=lambda row: abs(row["raw_margin_contribution"]),
        reverse=True,
    )[:12]
    contributions.reverse()
    fig = go.Figure(
        go.Bar(
            x=[row["raw_margin_contribution"] for row in contributions],
            y=[row["feature"] for row in contributions],
            orientation="h",
            marker_color=[
                RISK if row["raw_margin_contribution"] > 0 else TEAL
                for row in contributions
            ],
            customdata=[str(row["value"]) for row in contributions],
            hovertemplate=(
                "%{y}: %{x:.3f}<br>Saved feature value: %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_layout(title="Largest original-feature contributions")
    fig.update_xaxes(title="Raw margin contribution; positive raises model score")
    return _style(fig, height=460)
