"""
analytics.py
Statistical aggregations, KPI calculations, trend tables, correlation matrix,
and dynamic business insights for StayMetrics Pro.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

MONTH_ORDER: List[str] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

LEAD_TIME_BINS = [-1, 7, 30, 90, 180, 365, float("inf")]
LEAD_TIME_LABELS = [
    "0-7 days",
    "8-30 days",
    "31-90 days",
    "91-180 days",
    "181-365 days",
    "365+ days",
]


def filter_by_hotel(df: pd.DataFrame, hotel_choice: str) -> pd.DataFrame:
    """Return records matching the selected hotel type, or all records."""
    if not hotel_choice or hotel_choice == "All Hotels":
        return df
    return df[df["hotel"] == hotel_choice].copy()


def filter_by_hotel_and_month(
    df: pd.DataFrame, hotel_choice: str, month_choice: str
) -> pd.DataFrame:
    """Filter records by both hotel type and arrival month."""
    filtered = filter_by_hotel(df, hotel_choice)
    if month_choice and month_choice != "All Months":
        filtered = filtered[filtered["arrival_date_month"] == month_choice].copy()
    return filtered


def filter_explorer_data(
    df: pd.DataFrame, hotel_choice: str, status_choice: str
) -> pd.DataFrame:
    """Filter records for Data Explorer by hotel type and booking status."""
    filtered = filter_by_hotel(df, hotel_choice)
    if status_choice == "Cancelled":
        filtered = filtered[filtered["is_canceled"] == 1].copy()
    elif status_choice == "Non-Cancelled":
        filtered = filtered[filtered["is_canceled"] == 0].copy()
    return filtered


def compute_kpis(df: pd.DataFrame) -> Dict[str, float | int]:
    """Compute Total, Cancelled, Non-Cancelled bookings, and Cancellation Rate (%)."""
    total_bookings = int(len(df))
    if total_bookings == 0:
        return {
            "total_bookings": 0,
            "cancelled_bookings": 0,
            "non_cancelled_bookings": 0,
            "cancellation_rate": 0.0,
        }

    cancelled_bookings = int((df["is_canceled"] == 1).sum())
    non_cancelled_bookings = total_bookings - cancelled_bookings
    cancellation_rate = (cancelled_bookings / total_bookings) * 100.0

    return {
        "total_bookings": total_bookings,
        "cancelled_bookings": cancelled_bookings,
        "non_cancelled_bookings": non_cancelled_bookings,
        "cancellation_rate": cancellation_rate,
    }


def compute_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly booking volume and cancellation rate ordered Jan to Dec."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "arrival_date_month",
                "total_bookings",
                "cancelled_bookings",
                "non_cancelled_bookings",
                "cancellation_rate",
            ]
        )

    grouped = (
        df.groupby("arrival_date_month", as_index=False)
        .agg(
            total_bookings=("is_canceled", "count"),
            cancelled_bookings=("is_canceled", "sum"),
        )
    )
    grouped["non_cancelled_bookings"] = (
        grouped["total_bookings"] - grouped["cancelled_bookings"]
    )
    grouped["cancellation_rate"] = (
        grouped["cancelled_bookings"] / grouped["total_bookings"]
    ) * 100.0

    grouped["arrival_date_month"] = pd.Categorical(
        grouped["arrival_date_month"], categories=MONTH_ORDER, ordered=True
    )
    return grouped.sort_values("arrival_date_month").dropna(
        subset=["arrival_date_month"]
    )


def compute_hotel_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compute non-cancelled, cancelled, and cancellation rate grouped by hotel type."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "hotel",
                "total_bookings",
                "cancelled_bookings",
                "non_cancelled_bookings",
                "cancellation_rate",
            ]
        )

    grouped = (
        df.groupby("hotel", as_index=False)
        .agg(
            total_bookings=("is_canceled", "count"),
            cancelled_bookings=("is_canceled", "sum"),
        )
    )
    grouped["non_cancelled_bookings"] = (
        grouped["total_bookings"] - grouped["cancelled_bookings"]
    )
    grouped["cancellation_rate"] = (
        grouped["cancelled_bookings"] / grouped["total_bookings"]
    ) * 100.0
    return grouped.sort_values("cancellation_rate", ascending=False)


def compute_deposit_cancellation_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cancellation rates grouped by deposit policy."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "deposit_type",
                "total_bookings",
                "cancelled_bookings",
                "cancellation_rate",
            ]
        )

    grouped = (
        df.groupby("deposit_type", as_index=False)
        .agg(
            total_bookings=("is_canceled", "count"),
            cancelled_bookings=("is_canceled", "sum"),
        )
    )
    grouped["cancellation_rate"] = (
        grouped["cancelled_bookings"] / grouped["total_bookings"]
    ) * 100.0
    return grouped.sort_values("cancellation_rate", ascending=False)


def compute_lead_time_cancellation_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Group lead time into day intervals and compute cancellation rates."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "lead_time_group",
                "total_bookings",
                "cancelled_bookings",
                "cancellation_rate",
            ]
        )

    temp = df[["lead_time", "is_canceled"]].copy()
    temp["lead_time_group"] = pd.cut(
        temp["lead_time"],
        bins=LEAD_TIME_BINS,
        labels=LEAD_TIME_LABELS,
        right=True,
    )
    grouped = (
        temp.groupby("lead_time_group", as_index=False, observed=False)
        .agg(
            total_bookings=("is_canceled", "count"),
            cancelled_bookings=("is_canceled", "sum"),
        )
    )
    grouped["cancellation_rate"] = np.where(
        grouped["total_bookings"] > 0,
        (grouped["cancelled_bookings"] / grouped["total_bookings"]) * 100.0,
        0.0,
    )
    return grouped


def compute_adr_by_status(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Average Daily Rate (ADR, €) across Non-Cancelled vs Cancelled bookings."""
    adr_df = df[["adr", "is_canceled"]].copy()
    adr_df["booking_status"] = np.where(
        adr_df["is_canceled"] == 1, "Cancelled", "Non-Cancelled"
    )

    if adr_df.empty:
        return adr_df, pd.DataFrame(
            columns=["Booking Status", "Bookings", "Mean (€)", "Median (€)", "Std Dev", "Min (€)", "Max (€)"]
        )

    summary = (
        adr_df.groupby("booking_status", as_index=False)["adr"]
        .agg(
            Bookings="count",
            Mean="mean",
            Median="median",
            Std_Dev="std",
            Min="min",
            Max="max",
        )
    )
    summary["Std_Dev"] = summary["Std_Dev"].fillna(0.0)
    summary = summary.rename(
        columns={
            "booking_status": "Booking Status",
            "Mean": "Mean (€)",
            "Median": "Median (€)",
            "Std_Dev": "Std Dev",
            "Min": "Min (€)",
            "Max": "Max (€)",
        }
    )
    return adr_df, summary


def compute_descriptive_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate descriptive summary statistics for key numerical features."""
    features = [
        ("lead_time", "Lead Time (Days)"),
        ("adr", "Average Daily Rate (€)"),
        ("total_stay_nights", "Total Stay Duration (Nights)"),
        ("adults", "Adults"),
        ("children", "Children"),
        ("previous_cancellations", "Previous Cancellations"),
        ("booking_changes", "Booking Changes"),
    ]
    rows = []
    for col, label in features:
        if col in df.columns and not df[col].dropna().empty:
            s = df[col].dropna()
            rows.append(
                {
                    "Feature": label,
                    "Count": int(s.count()),
                    "Mean": round(float(s.mean()), 2),
                    "Median": round(float(s.median()), 2),
                    "Std Dev": round(float(s.std()), 2) if len(s) > 1 else 0.0,
                    "Min": round(float(s.min()), 2),
                    "Max": round(float(s.max()), 2),
                }
            )
    return pd.DataFrame(rows)


def compute_numeric_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across key numerical booking features."""
    cols = [
        ("is_canceled", "Cancelled (0/1)"),
        ("lead_time", "Lead Time"),
        ("total_stay_nights", "Stay Nights"),
        ("adults", "Adults"),
        ("children", "Children"),
        ("previous_cancellations", "Prev Cancels"),
        ("booking_changes", "Changes"),
        ("adr", "ADR (€)"),
    ]
    available = [c for c, _ in cols if c in df.columns]
    rename_map = {c: lbl for c, lbl in cols if c in available}
    corr_df = df[available].corr(numeric_only=True).round(2)
    corr_df = corr_df.rename(index=rename_map, columns=rename_map)
    return corr_df


def generate_dashboard_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Generate three short, dynamic business insights from the active dataset."""
    if df.empty:
        return [{"title": "No Records", "text": "No booking records available."}]

    insights: List[Dict[str, str]] = []

    # 1. Peak vs Lowest Cancellation Month
    monthly = compute_monthly_trend(df)
    if len(monthly) >= 2:
        peak = monthly.loc[monthly["cancellation_rate"].idxmax()]
        low = monthly.loc[monthly["cancellation_rate"].idxmin()]
        insights.append(
            {
                "title": "Peak Cancellation Season",
                "text": (
                    f"{peak['arrival_date_month']} records the highest cancellation rate at "
                    f"{peak['cancellation_rate']:.1f}% ({int(peak['cancelled_bookings']):,} cancelled), "
                    f"compared to {low['cancellation_rate']:.1f}% in {low['arrival_date_month']}."
                ),
            }
        )

    # 2. City Hotel vs Resort Hotel Comparison
    hotel_comp = compute_hotel_comparison(df)
    if len(hotel_comp) >= 2:
        top_h = hotel_comp.iloc[0]
        low_h = hotel_comp.iloc[-1]
        gap = top_h["cancellation_rate"] - low_h["cancellation_rate"]
        insights.append(
            {
                "title": "Property Type Risk Gap",
                "text": (
                    f"{top_h['hotel']} cancellations stand at {top_h['cancellation_rate']:.1f}%, "
                    f"running {gap:.1f} percentage points higher than {low_h['hotel']} "
                    f"({low_h['cancellation_rate']:.1f}%)."
                ),
            }
        )

    # 3. Lead Time & Advance Booking Impact
    cancelled_df = df[df["is_canceled"] == 1]
    confirmed_df = df[df["is_canceled"] == 0]
    if not cancelled_df.empty and not confirmed_df.empty:
        avg_c = float(cancelled_df["lead_time"].mean())
        avg_nc = float(confirmed_df["lead_time"].mean())
        insights.append(
            {
                "title": "Advance Booking Window",
                "text": (
                    f"Cancelled reservations are booked {avg_c:.0f} days ahead on average, "
                    f"compared to {avg_nc:.0f} days for fulfilled stays."
                ),
            }
        )

    return insights[:3]
