"""
app.py
StayMetrics Pro — Smart Hotel Booking Cancellation Analytics.
Automatically loads data/hotels.csv, caches preprocessing and Logistic Regression
training, and provides 5 operational analytics views.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    MONTH_ORDER,
    compute_adr_by_status,
    compute_deposit_cancellation_rates,
    compute_descriptive_summary,
    compute_hotel_comparison,
    compute_kpis,
    compute_lead_time_cancellation_rates,
    compute_monthly_trend,
    compute_numeric_correlation,
    filter_by_hotel_and_month,
    filter_explorer_data,
    generate_dashboard_insights,
)
from prediction import (
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX,
    predict_booking_cancellation,
    train_cancellation_model,
)
from utils import (
    BG_CARD,
    COLOR_HIGH_RISK,
    COLOR_LOW_RISK,
    COLOR_MED_RISK,
    COLOR_MUTED,
    COLOR_ORANGE,
    COLOR_TEAL,
    COLOR_TEXT,
    DATASET_PATH,
    DATASET_REL_PATH,
    apply_chart_theme,
    clean_hotel_data,
    load_custom_css,
    load_local_dataset,
    render_kpi_card,
    render_page_header,
)

PAGES = [
    "Dashboard",
    "Booking Analytics",
    "Cancellation Prediction",
    "Model Performance",
    "Data Explorer",
]

PAGE_LABELS = {
    "Dashboard": "📊  Dashboard",
    "Booking Analytics": "📈  Booking Analytics",
    "Cancellation Prediction": "🎯  Cancellation Prediction",
    "Model Performance": "⚙️  Model Performance",
    "Data Explorer": "🗂️  Data Explorer",
}


@st.cache_data(show_spinner="Loading hotel booking dataset...")
def get_cleaned_dataset(
    dataset_path_str: str,
) -> Tuple[pd.DataFrame | None, Dict[str, Any] | None, str | None]:
    """Load and clean data/hotels.csv once and cache across page navigation."""
    raw_df, err_msg = load_local_dataset(Path(dataset_path_str))
    if err_msg or raw_df is None:
        return None, None, err_msg
    cleaned_df, summary = clean_hotel_data(raw_df)
    return cleaned_df, summary, None


@st.cache_resource(show_spinner="Training Logistic Regression model...")
def get_trained_model(_df: pd.DataFrame, row_count: int) -> Dict[str, Any]:
    """Train and cache the Logistic Regression pipeline on the loaded dataset."""
    return train_cancellation_model(_df)


def init_session_state() -> None:
    """Initialize UI state keys."""
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None


def render_sidebar(df: pd.DataFrame | None, err_msg: str | None) -> str:
    """Render sidebar with branding, 5 navigation pages, and dataset status."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-card">
                <p class="brand-title">StayMetrics Pro</p>
                <p class="brand-subtitle">Hotel Cancellation Analytics</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            format_func=lambda page: PAGE_LABELS[page],
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        if df is not None and err_msg is None:
            st.markdown(
                f"""
                <div class="dataset-pill">
                    <div><span class="dot-ready"></span><strong>Dataset Loaded</strong></div>
                    <div style="margin-top:4px; color:#CBD5E1;">{html.escape(DATASET_REL_PATH.as_posix())}</div>
                    <div style="margin-top:2px; color:#94A3B8;">{len(df):,} bookings &middot; {df.shape[1]} columns</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="dataset-pill">
                    <div><span class="dot-error"></span><strong>Dataset Unavailable</strong></div>
                    <div style="margin-top:4px; color:#94A3B8;">Expected at {html.escape(DATASET_REL_PATH.as_posix())}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return selected_page


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard(df: pd.DataFrame) -> None:
    """Render Executive Dashboard with 4 KPIs, 3 charts, and 3 dynamic insights."""
    render_page_header(
        "Executive Dashboard",
        "Hotel booking volume, cancellation trends, and property performance overview.",
    )

    kpis = compute_kpis(df)

    # Four KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Bookings",
                f"{kpis['total_bookings']:,}",
                "All recorded reservations",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Cancelled Bookings",
                f"{kpis['cancelled_bookings']:,}",
                "Reservations not fulfilled",
                accent="orange",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Non-Cancelled Bookings",
                f"{kpis['non_cancelled_bookings']:,}",
                "Fulfilled reservations",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Cancellation Rate",
                f"{kpis['cancellation_rate']:.2f}%",
                "Cancelled / Total Bookings",
                accent="orange" if kpis["cancellation_rate"] >= 35.0 else "teal",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Row 1: Booking Status Donut Chart & Monthly Booking + Cancellation Trends
    left_col, right_col = st.columns([1, 1.55])

    with left_col:
        donut_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Non-Cancelled", "Cancelled"],
                    values=[kpis["non_cancelled_bookings"], kpis["cancelled_bookings"]],
                    hole=0.62,
                    marker={"colors": [COLOR_TEAL, COLOR_ORANGE]},
                    textinfo="percent+label",
                    textfont={"color": COLOR_TEXT, "size": 12},
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Bookings: %{value:,}<br>"
                        "Share: %{percent}<extra></extra>"
                    ),
                )
            ]
        )
        apply_chart_theme(donut_fig, "Booking Status Distribution", height=365)
        donut_fig.update_layout(
            legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"}
        )
        st.plotly_chart(donut_fig, width="stretch", theme=None)

    with right_col:
        monthly_df = compute_monthly_trend(df)
        trend_fig = go.Figure()
        trend_fig.add_trace(
            go.Bar(
                x=monthly_df["arrival_date_month"].astype(str),
                y=monthly_df["total_bookings"],
                name="Total Bookings",
                marker_color="rgba(45, 212, 191, 0.35)",
                marker_line_color=COLOR_TEAL,
                marker_line_width=1,
                yaxis="y",
                hovertemplate="<b>%{x}</b><br>Total Bookings: %{y:,}<extra></extra>",
            )
        )
        trend_fig.add_trace(
            go.Scatter(
                x=monthly_df["arrival_date_month"].astype(str),
                y=monthly_df["cancellation_rate"],
                name="Cancellation Rate (%)",
                mode="lines+markers",
                line={"color": COLOR_ORANGE, "width": 3},
                marker={"color": COLOR_ORANGE, "size": 7},
                yaxis="y2",
                customdata=monthly_df["cancelled_bookings"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Cancellation Rate: %{y:.2f}%<br>"
                    "Cancelled: %{customdata:,}<extra></extra>"
                ),
            )
        )
        apply_chart_theme(trend_fig, "Monthly Booking Volume & Cancellation Rate", height=365)
        trend_fig.update_layout(
            yaxis={
                "title": "Total Bookings",
                "gridcolor": "rgba(148, 163, 184, 0.14)",
                "tickfont": {"color": COLOR_MUTED},
                "title_font": {"color": COLOR_MUTED},
            },
            yaxis2={
                "title": "Cancellation Rate (%)",
                "overlaying": "y",
                "side": "right",
                "rangemode": "tozero",
                "showgrid": False,
                "tickfont": {"color": COLOR_ORANGE},
                "title_font": {"color": COLOR_ORANGE},
            },
            legend={"orientation": "h", "y": 1.08, "x": 1.0, "xanchor": "right"},
        )
        trend_fig.update_xaxes(title_text="Arrival Month", tickangle=-25)
        st.plotly_chart(trend_fig, width="stretch", theme=None)

    # Row 2: City Hotel vs Resort Hotel Comparison
    hotel_df = compute_hotel_comparison(df)
    hotel_fig = go.Figure(
        data=[
            go.Bar(
                name="Non-Cancelled",
                x=hotel_df["hotel"],
                y=hotel_df["non_cancelled_bookings"],
                marker_color=COLOR_TEAL,
                text=hotel_df["non_cancelled_bookings"].map(lambda v: f"{v:,}"),
                textposition="auto",
            ),
            go.Bar(
                name="Cancelled",
                x=hotel_df["hotel"],
                y=hotel_df["cancelled_bookings"],
                marker_color=COLOR_ORANGE,
                text=hotel_df["cancelled_bookings"].map(lambda v: f"{v:,}"),
                textposition="auto",
            ),
        ]
    )
    apply_chart_theme(hotel_fig, "City Hotel vs Resort Hotel Comparison", height=330)
    hotel_fig.update_layout(
        barmode="group",
        legend={"orientation": "h", "y": 1.08, "x": 1.0, "xanchor": "right"},
    )
    hotel_fig.update_yaxes(title_text="Number of Bookings")
    hotel_fig.update_xaxes(title_text="Hotel Type")
    st.plotly_chart(hotel_fig, width="stretch", theme=None)

    # Three Dynamically Generated Business Insights
    st.markdown("### Key Business Insights")
    insights = generate_dashboard_insights(df)
    insight_cols = st.columns(len(insights))
    for col, insight in zip(insight_cols, insights):
        with col:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="insight-title">{html.escape(insight['title'])}</div>
                    <p class="insight-body">{html.escape(insight['text'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 2: Booking Analytics
# ---------------------------------------------------------------------------
def render_booking_analytics(df: pd.DataFrame) -> None:
    """Render Booking Analytics with hotel/month filters and 4 charts + interpretations."""
    render_page_header(
        "Booking Analytics",
        "Analyze cancellation drivers across property types, deposit policies, lead times, and room rates.",
    )

    hotel_options = ["All Hotels"] + sorted(df["hotel"].unique().tolist())
    available_months = [m for m in MONTH_ORDER if m in set(df["arrival_date_month"].unique())]
    month_options = ["All Months"] + available_months

    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        selected_hotel = st.selectbox("Hotel Type", options=hotel_options)
    with f2:
        selected_month = st.selectbox("Arrival Month", options=month_options)

    filtered_df = filter_by_hotel_and_month(df, selected_hotel, selected_month)
    with f3:
        st.markdown(
            f"""
            <div class="sm-card" style="padding:0.65rem 1rem; margin-top:1.55rem; margin-bottom:0;">
                <span style="font-size:0.84rem; color:#CBD5E1;">
                    Filtered Scope: <strong style="color:#2DD4BF;">{len(filtered_df):,}</strong> bookings
                    ({html.escape(selected_hotel)} &middot; {html.escape(selected_month)})
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if filtered_df.empty:
        st.warning("No booking records match the selected Hotel Type and Month filters.")
        return

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Row 1: Hotel Type & Deposit Type
    col1, col2 = st.columns(2)

    with col1:
        hotel_df = compute_hotel_comparison(filtered_df)
        colors_h = [COLOR_ORANGE if i == 0 else COLOR_TEAL for i in range(len(hotel_df))]
        fig_h = go.Figure(
            data=[
                go.Bar(
                    x=hotel_df["hotel"],
                    y=hotel_df["cancellation_rate"],
                    marker_color=colors_h,
                    text=[f"{v:.1f}%" for v in hotel_df["cancellation_rate"]],
                    textposition="outside",
                    customdata=np.stack(
                        [hotel_df["total_bookings"], hotel_df["cancelled_bookings"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>Rate: %{y:.2f}%<br>"
                        "Total: %{customdata[0]:,}<br>Cancelled: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            ]
        )
        apply_chart_theme(fig_h, "Cancellation Rate by Hotel Type", height=350)
        fig_h.update_yaxes(
            title_text="Cancellation Rate (%)",
            range=[0, max(float(hotel_df["cancellation_rate"].max()) * 1.22, 10.0)],
        )
        fig_h.update_xaxes(title_text="Hotel Type")
        st.plotly_chart(fig_h, width="stretch", theme=None)

        if len(hotel_df) >= 2:
            top_h, low_h = hotel_df.iloc[0], hotel_df.iloc[-1]
            note_h = (
                f"In the current selection, {top_h['hotel']} has a {top_h['cancellation_rate']:.1f}% "
                f"cancellation rate ({int(top_h['cancelled_bookings']):,} of {int(top_h['total_bookings']):,}), "
                f"compared to {low_h['cancellation_rate']:.1f}% for {low_h['hotel']}."
            )
        else:
            only_h = hotel_df.iloc[0]
            note_h = (
                f"{only_h['hotel']} records a {only_h['cancellation_rate']:.1f}% cancellation rate "
                f"({int(only_h['cancelled_bookings']):,} cancelled out of {int(only_h['total_bookings']):,} bookings)."
            )
        st.markdown(
            f'<div class="chart-note"><span class="chart-note-label">Insight: </span>{html.escape(note_h)}</div>',
            unsafe_allow_html=True,
        )

    with col2:
        dep_df = compute_deposit_cancellation_rates(filtered_df)
        colors_d = [COLOR_ORANGE if r >= 50.0 else COLOR_TEAL for r in dep_df["cancellation_rate"]]
        fig_d = go.Figure(
            data=[
                go.Bar(
                    x=dep_df["deposit_type"],
                    y=dep_df["cancellation_rate"],
                    marker_color=colors_d,
                    text=[f"{v:.1f}%" for v in dep_df["cancellation_rate"]],
                    textposition="outside",
                    customdata=np.stack(
                        [dep_df["total_bookings"], dep_df["cancelled_bookings"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>Rate: %{y:.2f}%<br>"
                        "Total: %{customdata[0]:,}<br>Cancelled: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            ]
        )
        apply_chart_theme(fig_d, "Cancellation Rate by Deposit Type", height=350)
        fig_d.update_yaxes(
            title_text="Cancellation Rate (%)",
            range=[0, max(float(dep_df["cancellation_rate"].max()) * 1.22, 10.0)],
        )
        fig_d.update_xaxes(title_text="Deposit Type")
        st.plotly_chart(fig_d, width="stretch", theme=None)

        if len(dep_df) >= 2:
            top_d, low_d = dep_df.iloc[0], dep_df.iloc[-1]
            note_d = (
                f"'{top_d['deposit_type']}' shows the highest cancellation rate at {top_d['cancellation_rate']:.1f}% "
                f"({int(top_d['total_bookings']):,} bookings), while '{low_d['deposit_type']}' is lowest at "
                f"{low_d['cancellation_rate']:.1f}%."
            )
        else:
            only_d = dep_df.iloc[0]
            note_d = (
                f"'{only_d['deposit_type']}' shows a {only_d['cancellation_rate']:.1f}% cancellation rate "
                f"across {int(only_d['total_bookings']):,} bookings."
            )
        st.markdown(
            f'<div class="chart-note"><span class="chart-note-label">Insight: </span>{html.escape(note_d)}</div>',
            unsafe_allow_html=True,
        )

    # Row 2: Lead Time vs Cancellation & ADR by Booking Status
    col3, col4 = st.columns(2)

    with col3:
        lt_df = compute_lead_time_cancellation_rates(filtered_df)
        fig_lt = go.Figure(
            data=[
                go.Bar(
                    x=lt_df["lead_time_group"].astype(str),
                    y=lt_df["cancellation_rate"],
                    marker_color=COLOR_ORANGE,
                    text=[f"{v:.1f}%" for v in lt_df["cancellation_rate"]],
                    textposition="outside",
                    customdata=np.stack(
                        [lt_df["total_bookings"], lt_df["cancelled_bookings"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{x}</b><br>Rate: %{y:.2f}%<br>"
                        "Total: %{customdata[0]:,}<br>Cancelled: %{customdata[1]:,}<extra></extra>"
                    ),
                )
            ]
        )
        apply_chart_theme(fig_lt, "Lead Time vs Cancellation Rate", height=350)
        fig_lt.update_yaxes(
            title_text="Cancellation Rate (%)",
            range=[0, max(float(lt_df["cancellation_rate"].max()) * 1.22, 10.0)],
        )
        fig_lt.update_xaxes(title_text="Lead Time Window")
        st.plotly_chart(fig_lt, width="stretch", theme=None)

        valid_lt = lt_df[lt_df["total_bookings"] > 0]
        if len(valid_lt) >= 2:
            max_lt = valid_lt.loc[valid_lt["cancellation_rate"].idxmax()]
            min_lt = valid_lt.loc[valid_lt["cancellation_rate"].idxmin()]
            note_lt = (
                f"Cancellation rate peaks at {max_lt['cancellation_rate']:.1f}% for bookings made "
                f"{max_lt['lead_time_group']} in advance, versus {min_lt['cancellation_rate']:.1f}% for "
                f"{min_lt['lead_time_group']}."
            )
        else:
            only_lt = valid_lt.iloc[0]
            note_lt = (
                f"Bookings in the {only_lt['lead_time_group']} window show a "
                f"{only_lt['cancellation_rate']:.1f}% cancellation rate."
            )
        st.markdown(
            f'<div class="chart-note"><span class="chart-note-label">Insight: </span>{html.escape(note_lt)}</div>',
            unsafe_allow_html=True,
        )

    with col4:
        adr_df, _ = compute_adr_by_status(filtered_df)
        nc_adr = adr_df[adr_df["booking_status"] == "Non-Cancelled"]["adr"]
        c_adr = adr_df[adr_df["booking_status"] == "Cancelled"]["adr"]

        fig_adr = go.Figure()
        fig_adr.add_trace(
            go.Box(
                y=nc_adr,
                name="Non-Cancelled",
                marker_color=COLOR_TEAL,
                boxmean=True,
                boxpoints="outliers",
            )
        )
        fig_adr.add_trace(
            go.Box(
                y=c_adr,
                name="Cancelled",
                marker_color=COLOR_ORANGE,
                boxmean=True,
                boxpoints="outliers",
            )
        )
        apply_chart_theme(fig_adr, "Average Daily Rate (€) by Booking Status", height=350)

        q99 = float(adr_df["adr"].quantile(0.99)) if not adr_df.empty else 300.0
        if float(adr_df["adr"].max()) > q99 * 1.5 and q99 > 0:
            fig_adr.update_yaxes(title_text="Average Daily Rate (€)", range=[0, q99 * 1.18])
        else:
            fig_adr.update_yaxes(title_text="Average Daily Rate (€)")

        st.plotly_chart(fig_adr, width="stretch", theme=None)

        mean_c = float(c_adr.mean()) if not c_adr.empty else 0.0
        mean_nc = float(nc_adr.mean()) if not nc_adr.empty else 0.0
        med_c = float(c_adr.median()) if not c_adr.empty else 0.0
        med_nc = float(nc_adr.median()) if not nc_adr.empty else 0.0
        note_adr = (
            f"Cancelled bookings average €{mean_c:.2f} per night (median €{med_c:.2f}), compared to "
            f"€{mean_nc:.2f} (median €{med_nc:.2f}) for non-cancelled stays."
        )
        st.markdown(
            f'<div class="chart-note"><span class="chart-note-label">Insight: </span>{html.escape(note_adr)}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 3: Cancellation Prediction
# ---------------------------------------------------------------------------
def build_risk_gauge(probability_pct: float, risk_level: str) -> go.Figure:
    """Create a semicircular Plotly risk gauge using Green/Yellow/Red zones."""
    bar_color = {
        "Low": COLOR_LOW_RISK,
        "Medium": COLOR_MED_RISK,
        "High": COLOR_HIGH_RISK,
    }.get(risk_level, COLOR_MED_RISK)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability_pct, 1),
            number={"suffix": "%", "font": {"size": 34, "color": COLOR_TEXT}},
            title={"text": "Cancellation Risk Gauge", "font": {"size": 14, "color": COLOR_MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLOR_MUTED},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#111D2E",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, LOW_RISK_MAX], "color": "rgba(34, 197, 94, 0.22)"},
                    {"range": [LOW_RISK_MAX, MEDIUM_RISK_MAX], "color": "rgba(234, 179, 8, 0.22)"},
                    {"range": [MEDIUM_RISK_MAX, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": COLOR_TEXT, "width": 3},
                    "thickness": 0.8,
                    "value": probability_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=275,
        paper_bgcolor=BG_CARD,
        font={"color": COLOR_TEXT, "family": "Inter, Segoe UI, sans-serif"},
        margin={"t": 48, "b": 16, "l": 28, "r": 28},
    )
    return fig


def render_cancellation_prediction(df: pd.DataFrame, model_bundle: Dict[str, Any]) -> None:
    """Render two-column prediction form, full-width analyze button, and risk gauge."""
    render_page_header(
        "Cancellation Prediction",
        "Estimate booking cancellation probability using the trained Logistic Regression model.",
    )

    st.markdown(
        f"""
        <div class="threshold-bar">
            <span><strong style="color:#22C55E;">Low Risk:</strong> &lt; {LOW_RISK_MAX:.0f}%</span>
            <span><strong style="color:#EAB308;">Medium Risk:</strong> {LOW_RISK_MAX:.0f}% – {MEDIUM_RISK_MAX - 0.1:.1f}%</span>
            <span><strong style="color:#EF4444;">High Risk:</strong> &ge; {MEDIUM_RISK_MAX:.0f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            hotel_type = st.selectbox("Hotel Type", options=model_bundle["hotel_options"])
            lead_time = st.number_input(
                "Lead Time (Days)", min_value=0, max_value=1000, value=60, step=1
            )
            adults = st.number_input(
                "Number of Adults", min_value=1, max_value=20, value=2, step=1
            )
            total_stay_nights = st.number_input(
                "Total Stay Duration (Nights)", min_value=1, max_value=90, value=3, step=1
            )
        with c2:
            deposit_type = st.selectbox(
                "Deposit Type", options=model_bundle["deposit_options"]
            )
            previous_cancellations = st.number_input(
                "Previous Cancellations", min_value=0, max_value=50, value=0, step=1
            )
            adr = st.number_input(
                "Average Daily Rate (ADR, €)",
                min_value=0.0,
                max_value=5000.0,
                value=100.0,
                step=5.0,
                help="Nightly room rate in Euros (€), matching the dataset unit.",
            )

        submitted = st.form_submit_button("Analyze Cancellation Risk", width="stretch")

    if submitted:
        payload = {
            "hotel": hotel_type,
            "lead_time": lead_time,
            "adults": adults,
            "total_stay_nights": total_stay_nights,
            "deposit_type": deposit_type,
            "previous_cancellations": previous_cancellations,
            "adr": adr,
        }
        st.session_state["last_prediction"] = predict_booking_cancellation(
            model_bundle, payload
        )

    pred = st.session_state.get("last_prediction")
    if pred is None:
        return

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    risk_level = pred["risk_level"]
    risk_accent = {"Low": "green", "Medium": "yellow", "High": "red"}.get(
        risk_level, "yellow"
    )
    risk_badge_cls = {
        "Low": "risk-badge risk-low",
        "Medium": "risk-badge risk-medium",
        "High": "risk-badge risk-high",
    }.get(risk_level, "risk-badge risk-medium")

    res_left, res_right = st.columns([1.15, 1])

    with res_left:
        k1, k2 = st.columns(2)
        with k1:
            st.markdown(
                render_kpi_card(
                    "Predicted Booking Status",
                    pred["status_label"],
                    "Logistic Regression output",
                    accent=risk_accent,
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    "Cancellation Probability",
                    f"{pred['probability_pct']:.1f}%",
                    f"Risk Tier: {risk_level} Risk",
                    accent=risk_accent,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sm-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
                    <span class="sm-card-title" style="margin:0;">Prediction Explanation</span>
                    <span class="{risk_badge_cls}">{html.escape(risk_level)} Risk</span>
                </div>
                <p class="sm-card-text">{html.escape(pred['explanation'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_right:
        gauge_fig = build_risk_gauge(pred["probability_pct"], risk_level)
        st.plotly_chart(gauge_fig, width="stretch", theme=None)


# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(model_bundle: Dict[str, Any]) -> None:
    """Render Model Performance page with 5 metric cards, Confusion Matrix, and ROC Curve."""
    render_page_header(
        "Model Performance",
        "Held-out 20% test evaluation of the Logistic Regression cancellation model.",
    )

    # 5 Metric Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            render_kpi_card(
                "Accuracy",
                f"{model_bundle['accuracy'] * 100:.2f}%",
                "Correct predictions",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_kpi_card(
                "Precision",
                f"{model_bundle['precision'] * 100:.2f}%",
                "Cancelled class precision",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_kpi_card(
                "Recall",
                f"{model_bundle['recall'] * 100:.2f}%",
                "Cancelled class recall",
                accent="orange",
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            render_kpi_card(
                "F1 Score",
                f"{model_bundle['f1_score'] * 100:.2f}%",
                "Precision-recall balance",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with m5:
        st.markdown(
            render_kpi_card(
                "ROC-AUC",
                f"{model_bundle['roc_auc']:.3f}",
                "Class separation score",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Training and Testing Dataset Sizes
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            render_kpi_card(
                "Training Set (80%)",
                f"{model_bundle['train_size']:,}",
                "Stratified split, random_state=42",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            render_kpi_card(
                "Testing Set (20%)",
                f"{model_bundle['test_size']:,}",
                "Unseen evaluation records",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            render_kpi_card(
                "Leakage Control",
                "7 Booking Features",
                "Preprocessing fitted on train only",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Confusion Matrix & ROC Curve
    chart_l, chart_r = st.columns(2)

    with chart_l:
        cm = model_bundle["confusion_matrix"]
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted: Not Cancelled", "Predicted: Cancelled"],
                y=["Actual: Not Cancelled", "Actual: Cancelled"],
                text=cm,
                texttemplate="%{text:,}",
                textfont={"size": 15, "color": COLOR_TEXT},
                colorscale=[[0, "#111D2E"], [1, "#0D9488"]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>",
            )
        )
        apply_chart_theme(cm_fig, "Confusion Matrix (20% Test Split)", height=360)
        cm_fig.update_yaxes(autorange="reversed")
        st.plotly_chart(cm_fig, width="stretch", theme=None)

    with chart_r:
        roc_fig = go.Figure()
        roc_fig.add_trace(
            go.Scatter(
                x=model_bundle["roc_fpr"],
                y=model_bundle["roc_tpr"],
                mode="lines",
                name=f"Logistic Regression (AUC = {model_bundle['roc_auc']:.3f})",
                line={"color": COLOR_TEAL, "width": 3},
                fill="tozeroy",
                fillcolor="rgba(45, 212, 191, 0.12)",
            )
        )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline (AUC = 0.500)",
                line={"color": COLOR_MUTED, "width": 1.5, "dash": "dash"},
            )
        )
        apply_chart_theme(roc_fig, "ROC Curve (Test Set)", height=360)
        roc_fig.update_xaxes(title_text="False Positive Rate", range=[0, 1])
        roc_fig.update_yaxes(title_text="True Positive Rate", range=[0, 1.02])
        roc_fig.update_layout(
            legend={"orientation": "h", "y": -0.2, "x": 0.5, "xanchor": "center"}
        )
        st.plotly_chart(roc_fig, width="stretch", theme=None)

    # Simple Evaluation Explanation
    tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    st.markdown(
        f"""
        <div class="sm-card">
            <div class="sm-card-title">Evaluation Summary</div>
            <p class="sm-card-text">
                Evaluated on <strong>{model_bundle['test_size']:,}</strong> held-out bookings, the Logistic Regression
                model achieves <strong>{model_bundle['accuracy'] * 100:.2f}%</strong> overall accuracy and a
                <strong>{model_bundle['roc_auc']:.3f}</strong> ROC-AUC score. Out of actual cancellations, it identifies
                <strong>{tp:,}</strong> true positives (Recall: <strong>{model_bundle['recall'] * 100:.2f}%</strong>)
                with <strong>{model_bundle['precision'] * 100:.2f}%</strong> precision, while correctly confirming
                <strong>{tn:,}</strong> non-cancelled stays ({fp:,} false alarms, {fn:,} missed cancellations).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 5: Data Explorer
# ---------------------------------------------------------------------------
def render_data_explorer(df: pd.DataFrame, summary: Dict[str, Any]) -> None:
    """Render Data Explorer with quality KPIs, filters, preview, stats, correlation, and cleaning summary."""
    render_page_header(
        "Data Explorer",
        "Inspect dataset quality, filtered records, descriptive statistics, and feature correlations.",
    )

    # Dataset Quality KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi_card(
                "Total Records",
                f"{summary['total_rows']:,}",
                f"Loaded from {DATASET_REL_PATH.as_posix()}",
                accent="teal",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                "Total Columns",
                f"{summary['total_columns']:,}",
                f"Includes engineered stay nights",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Missing Values",
                f"{summary['missing_before']:,} → {summary['missing_after']:,}",
                "Before cleaning → After cleaning",
                accent="teal" if summary["missing_after"] == 0 else "orange",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                "Duplicate Records",
                f"{summary['duplicate_count']:,}",
                "Retained (separate guest bookings)",
                accent="neutral",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Filters: Hotel Type & Booking Status
    hotel_opts = ["All Hotels"] + sorted(df["hotel"].unique().tolist())
    status_opts = ["All Bookings", "Cancelled", "Non-Cancelled"]

    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    with f1:
        sel_hotel = st.selectbox("Filter by Hotel Type", options=hotel_opts, key="exp_hotel")
    with f2:
        sel_status = st.selectbox("Filter by Booking Status", options=status_opts, key="exp_status")

    filtered_df = filter_explorer_data(df, sel_hotel, sel_status)
    with f3:
        st.markdown(
            f"""
            <div class="sm-card" style="padding:0.65rem 1rem; margin-top:1.55rem; margin-bottom:0;">
                <span style="font-size:0.84rem; color:#CBD5E1;">
                    Matching Rows: <strong style="color:#2DD4BF;">{len(filtered_df):,}</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Dataset Preview
    st.markdown("### Dataset Preview (First 100 Rows)")
    st.dataframe(filtered_df.head(100), width="stretch", hide_index=True)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Descriptive Statistics & Numerical Correlation Heatmap
    desc_col, corr_col = st.columns([1.05, 1.15])

    with desc_col:
        st.markdown("### Descriptive Statistics")
        if filtered_df.empty:
            st.info("No records match the current filter.")
        else:
            st.dataframe(
                compute_descriptive_summary(filtered_df),
                width="stretch",
                hide_index=True,
            )

    with corr_col:
        st.markdown("### Numerical Correlation Heatmap")
        if len(filtered_df) < 2:
            st.info("At least 2 records are required to compute correlations.")
        else:
            corr_df = compute_numeric_correlation(filtered_df)
            corr_fig = go.Figure(
                data=go.Heatmap(
                    z=corr_df.values,
                    x=corr_df.columns.tolist(),
                    y=corr_df.index.tolist(),
                    zmin=-1,
                    zmax=1,
                    text=corr_df.values,
                    texttemplate="%{text:.2f}",
                    textfont={"size": 11, "color": COLOR_TEXT},
                    colorscale=[[0.0, COLOR_ORANGE], [0.5, "#111D2E"], [1.0, COLOR_TEAL]],
                    hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<extra></extra>",
                )
            )
            apply_chart_theme(corr_fig, "Pearson Correlation Matrix", height=360)
            corr_fig.update_xaxes(tickangle=-30)
            corr_fig.update_yaxes(autorange="reversed")
            st.plotly_chart(corr_fig, width="stretch", theme=None)

    # Data Preprocessing Summary
    st.markdown("### Data Preprocessing Summary")
    ops_html = "".join(
        f"<li style='margin-bottom:0.35rem;'>{html.escape(op)}</li>"
        for op in summary["operations"]
    )
    st.markdown(
        f"""
        <div class="sm-card">
            <ul style="margin:0; padding-left:1.2rem; color:#CBD5E1; font-size:0.88rem; line-height:1.5;">
                {ops_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="StayMetrics Pro | Hotel Cancellation Analytics",
        page_icon="🏨",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_custom_css(Path(__file__).parent / "assets" / "style.css")
    init_session_state()

    df, summary, err_msg = get_cleaned_dataset(str(DATASET_PATH))
    selected_page = render_sidebar(df, err_msg)

    if err_msg or df is None or summary is None:
        render_page_header(
            "StayMetrics Pro",
            "Hotel Booking Cancellation Analytics",
        )
        st.error(err_msg or "Failed to load local dataset.")
        st.stop()

    try:
        model_bundle = get_trained_model(df, len(df))
    except Exception as exc:
        st.error(f"Model training error: {exc}")
        st.stop()

    if selected_page == "Dashboard":
        render_dashboard(df)
    elif selected_page == "Booking Analytics":
        render_booking_analytics(df)
    elif selected_page == "Cancellation Prediction":
        render_cancellation_prediction(df, model_bundle)
    elif selected_page == "Model Performance":
        render_model_performance(model_bundle)
    elif selected_page == "Data Explorer":
        render_data_explorer(df, summary)


if __name__ == "__main__":
    main()
