"""
utils.py
Shared helper functions for automatic local CSV loading, validation, data cleaning,
UI card rendering, and consistent Plotly chart theming in StayMetrics Pro.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Theme Color Palette
BG_MAIN = "#0B1220"
BG_SIDEBAR = "#111D2E"
BG_CARD = "#152235"
COLOR_TEAL = "#2DD4BF"
COLOR_ORANGE = "#F97316"
COLOR_TEXT = "#F8FAFC"
COLOR_MUTED = "#94A3B8"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"

# Risk Level Colors
COLOR_LOW_RISK = "#22C55E"
COLOR_MED_RISK = "#EAB308"
COLOR_HIGH_RISK = "#EF4444"

# Relative path to the local Hotel Booking Demand dataset
DATASET_REL_PATH = Path("data") / "hotels.csv"
DATASET_PATH = Path(__file__).resolve().parent / DATASET_REL_PATH

# Core columns expected in standard Hotel Booking Demand datasets
REQUIRED_COLUMNS: List[str] = [
    "hotel",
    "is_canceled",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "meal",
    "deposit_type",
    "previous_cancellations",
    "booking_changes",
    "adr",
    "customer_type",
]


def load_custom_css(css_path: Path) -> None:
    """Read custom CSS file and inject it into the Streamlit application."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def load_local_dataset(
    dataset_path: Path = DATASET_PATH,
) -> Tuple[pd.DataFrame | None, str | None]:
    """
    Load the local Hotel Booking Demand CSV file and validate required columns.

    Returns:
        (dataframe, error_message): dataframe is None when file is missing or invalid.
    """
    if not dataset_path.exists():
        return (
            None,
            f"Dataset file not found at '{DATASET_REL_PATH.as_posix()}'. "
            "Please place the original Hotel Booking Demand CSV file at 'data/hotels.csv' "
            "inside the project directory and restart the application.",
        )

    na_markers = ["NA", "NULL", "null", "N/A", "n/a", "na", "NaN", "nan", ""]

    try:
        df = pd.read_csv(dataset_path, na_values=na_markers, keep_default_na=True)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(
                dataset_path,
                encoding="latin-1",
                na_values=na_markers,
                keep_default_na=True,
            )
        except Exception as exc:
            return None, f"Unable to decode '{DATASET_REL_PATH.as_posix()}': {exc}"
    except pd.errors.EmptyDataError:
        return None, f"The dataset file '{DATASET_REL_PATH.as_posix()}' is empty."
    except pd.errors.ParserError as exc:
        return None, f"Invalid CSV format in '{DATASET_REL_PATH.as_posix()}': {exc}"
    except Exception as exc:
        return None, f"Unexpected error while loading dataset: {exc}"

    if df.empty or len(df.columns) == 0:
        return None, f"The dataset '{DATASET_REL_PATH.as_posix()}' contains no records."

    df.columns = df.columns.astype(str).str.strip()

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            None,
            "Dataset validation failed. Missing required columns: "
            + ", ".join(missing_cols),
        )

    return df, None


def clean_hotel_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean missing or invalid values while preserving identical booking rows,
    derive total_stay_nights, and record a transparent preprocessing summary.
    """
    df = raw_df.copy()

    raw_rows, raw_cols = df.shape
    missing_series = df.isna().sum()
    missing_by_column = {
        str(col): int(cnt) for col, cnt in missing_series.items() if cnt > 0
    }
    missing_before = int(missing_series.sum())
    duplicate_count = int(df.duplicated().sum())
    operations: List[str] = []

    # 1. Keep only valid binary target values (0 or 1)
    df["is_canceled"] = pd.to_numeric(df["is_canceled"], errors="coerce")
    invalid_target = int((~df["is_canceled"].isin([0, 1])).sum())
    if invalid_target > 0:
        df = df[df["is_canceled"].isin([0, 1])].copy()
        operations.append(
            f"Removed {invalid_target:,} record(s) with invalid 'is_canceled' values."
        )
    df["is_canceled"] = df["is_canceled"].astype(int)

    # 2. Fill missing 'children' with 0
    df["children"] = pd.to_numeric(df["children"], errors="coerce")
    children_missing = int(df["children"].isna().sum())
    if children_missing > 0:
        df["children"] = df["children"].fillna(0)
        operations.append(
            f"Filled {children_missing:,} missing value(s) in 'children' with 0."
        )
    df["children"] = df["children"].astype(int)

    # 3. Impute remaining required numeric columns using median
    numeric_cols = [
        "lead_time",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "previous_cancellations",
        "booking_changes",
        "adr",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        col_missing = int(df[col].isna().sum())
        if col_missing > 0:
            median_val = float(df[col].median()) if not df[col].dropna().empty else 0.0
            df[col] = df[col].fillna(median_val)
            operations.append(
                f"Imputed {col_missing:,} missing value(s) in '{col}' with median ({median_val:.2f})."
            )

    # Clip negative ADR values to 0.0 EUR
    neg_adr_count = int((df["adr"] < 0).sum())
    if neg_adr_count > 0:
        df.loc[df["adr"] < 0, "adr"] = 0.0
        operations.append(
            f"Adjusted {neg_adr_count:,} negative 'adr' record(s) to €0.00."
        )

    # 4. Clean required categorical columns
    cat_cols = ["hotel", "arrival_date_month", "meal", "deposit_type", "customer_type"]
    for col in cat_cols:
        col_missing = int(df[col].isna().sum())
        if col_missing > 0:
            mode_vals = df[col].dropna().mode()
            fill_val = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)
            operations.append(
                f"Filled {col_missing:,} missing value(s) in '{col}' with mode ('{fill_val}')."
            )
        df[col] = df[col].astype(str).str.strip()

    df["arrival_date_month"] = df["arrival_date_month"].str.title()

    # 5. Clean optional columns if present in the CSV
    if "babies" in df.columns:
        df["babies"] = pd.to_numeric(df["babies"], errors="coerce")
        babies_missing = int(df["babies"].isna().sum())
        if babies_missing > 0:
            df["babies"] = df["babies"].fillna(0)
            operations.append(
                f"Filled {babies_missing:,} missing value(s) in 'babies' with 0."
            )
        df["babies"] = df["babies"].astype(int)

    for opt_col, default_val in [
        ("country", "Unknown"),
        ("agent", "Not Specified"),
        ("company", "Not Specified"),
    ]:
        if opt_col in df.columns:
            opt_missing = int(df[opt_col].isna().sum())
            if opt_missing > 0:
                df[opt_col] = df[opt_col].fillna(default_val).astype(str)
                operations.append(
                    f"Replaced {opt_missing:,} missing/NULL value(s) in '{opt_col}' with '{default_val}'."
                )

    for col in df.columns:
        if df[col].isna().any():
            cnt = int(df[col].isna().sum())
            if pd.api.types.is_numeric_dtype(df[col]):
                med = float(df[col].median()) if not df[col].dropna().empty else 0.0
                df[col] = df[col].fillna(med)
                operations.append(
                    f"Imputed {cnt:,} missing value(s) in '{col}' with median ({med:.2f})."
                )
            else:
                df[col] = df[col].fillna("Unknown").astype(str)
                operations.append(
                    f"Filled {cnt:,} missing value(s) in '{col}' with 'Unknown'."
                )

    # 6. Feature engineering: total stay duration
    df["total_stay_nights"] = (
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    )
    operations.append(
        "Engineered 'total_stay_nights' = 'stays_in_weekend_nights' + 'stays_in_week_nights'."
    )

    if duplicate_count > 0:
        operations.append(
            f"Retained {duplicate_count:,} identical booking record(s) because separate customers "
            "or group reservations can legitimately share identical booking attributes."
        )

    summary = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "missing_before": missing_before,
        "missing_after": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_column,
        "duplicate_count": duplicate_count,
        "operations": operations,
    }
    return df, summary


def render_page_header(title: str, subtitle: str) -> None:
    """Render a compact, consistent header banner for each application page."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str, value: str, caption: str = "", accent: str = "neutral"
) -> str:
    """Build HTML markup for a rounded KPI card."""
    card_cls = {
        "teal": "kpi-card kpi-card-teal",
        "orange": "kpi-card kpi-card-orange",
        "green": "kpi-card kpi-card-green",
        "yellow": "kpi-card kpi-card-yellow",
        "red": "kpi-card kpi-card-red",
        "neutral": "kpi-card kpi-card-neutral",
    }.get(accent, "kpi-card kpi-card-neutral")

    val_cls = {
        "teal": "kpi-value kpi-value-teal",
        "orange": "kpi-value kpi-value-orange",
        "green": "kpi-value kpi-value-green",
        "yellow": "kpi-value kpi-value-yellow",
        "red": "kpi-value kpi-value-red",
        "neutral": "kpi-value",
    }.get(accent, "kpi-value")

    caption_html = (
        f'<div class="kpi-caption">{html.escape(caption)}</div>' if caption else ""
    )
    return (
        f'<div class="{card_cls}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        f"{caption_html}"
        f"</div>"
    )


def apply_chart_theme(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply consistent dark navy card styling to Plotly figures."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 15, "color": COLOR_TEXT},
            "x": 0.02,
            "xanchor": "left",
        },
        height=height,
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font={"color": COLOR_TEXT, "family": "Inter, Segoe UI, sans-serif", "size": 12},
        margin={"t": 54, "b": 42, "l": 50, "r": 24},
        xaxis={
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": COLOR_MUTED},
            "title_font": {"color": COLOR_MUTED},
        },
        yaxis={
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": COLOR_MUTED},
            "title_font": {"color": COLOR_MUTED},
        },
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": COLOR_TEXT}},
        hoverlabel={
            "bgcolor": BG_SIDEBAR,
            "bordercolor": COLOR_TEAL,
            "font": {"color": COLOR_TEXT},
        },
    )
    return fig
