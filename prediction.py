"""
prediction.py
Logistic Regression model training, held-out evaluation metrics (Accuracy, Precision,
Recall, F1 Score, ROC-AUC, Confusion Matrix, ROC Curve), and risk prediction
for StayMetrics Pro.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Consistent risk tier thresholds (percentage)
LOW_RISK_MAX = 35.0
MEDIUM_RISK_MAX = 65.0

# Only booking-time attributes (explicitly excludes reservation_status & reservation_status_date)
CATEGORICAL_FEATURES: List[str] = ["hotel", "deposit_type"]
NUMERIC_FEATURES: List[str] = [
    "lead_time",
    "adults",
    "total_stay_nights",
    "previous_cancellations",
    "adr",
]
MODEL_FEATURES: List[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def train_cancellation_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train a Logistic Regression pipeline using an 80:20 stratified train-test split.
    Preprocessing (StandardScaler + OneHotEncoder) is fitted strictly on training data
    to prevent data leakage.
    """
    work_df = df.copy()

    if "total_stay_nights" not in work_df.columns:
        work_df["total_stay_nights"] = (
            work_df["stays_in_weekend_nights"] + work_df["stays_in_week_nights"]
        )

    model_df = work_df[MODEL_FEATURES + ["is_canceled"]].dropna().copy()
    X = model_df[MODEL_FEATURES]
    y = model_df["is_canceled"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Both Cancelled (1) and Non-Cancelled (0) records are required to train the model."
        )
    if len(model_df) < 10:
        raise ValueError(
            "At least 10 valid records are required for an 80:20 train-test split."
        )

    # 80:20 stratified split with fixed random state
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    # Fit preprocessing + Logistic Regression strictly on training data
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out 20% test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return {
        "pipeline": pipeline,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
        "hotel_options": sorted(X["hotel"].astype(str).unique().tolist()),
        "deposit_options": sorted(X["deposit_type"].astype(str).unique().tolist()),
    }


def classify_risk_level(probability_pct: float) -> str:
    """
    Map cancellation probability (%) to consistent risk tiers:
    - Low Risk: < 35%
    - Medium Risk: 35% to < 65%
    - High Risk: >= 65%
    """
    if probability_pct < LOW_RISK_MAX:
        return "Low"
    if probability_pct < MEDIUM_RISK_MAX:
        return "Medium"
    return "High"


def _readable_feature_label(raw_name: str, input_data: Dict[str, Any]) -> str:
    """Convert internal pipeline feature names into readable labels."""
    if raw_name == "num__lead_time":
        return f"lead time ({int(input_data['lead_time'])} days)"
    if raw_name == "num__adults":
        return f"number of adults ({int(input_data['adults'])})"
    if raw_name == "num__total_stay_nights":
        return f"stay duration ({int(input_data['total_stay_nights'])} nights)"
    if raw_name == "num__previous_cancellations":
        return f"previous cancellations ({int(input_data['previous_cancellations'])})"
    if raw_name == "num__adr":
        return f"average daily rate (€{float(input_data['adr']):.2f})"
    if raw_name.startswith("cat__hotel_"):
        return f"hotel type ({raw_name.replace('cat__hotel_', '')})"
    if raw_name.startswith("cat__deposit_type_"):
        return f"deposit policy ({raw_name.replace('cat__deposit_type_', '')})"
    return raw_name


def _explain_prediction(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    input_data: Dict[str, Any],
    prob_pct: float,
    risk_level: str,
) -> str:
    """Generate a concise explanation from Logistic Regression feature contributions."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(input_df)
    values = (
        transformed.toarray()[0]
        if hasattr(transformed, "toarray")
        else np.asarray(transformed)[0]
    )

    names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]

    contributions: List[Tuple[str, float]] = []
    for name, val, coef in zip(names, values, coefs):
        if str(name).startswith("cat__") and val == 0:
            continue
        contributions.append(
            (_readable_feature_label(str(name), input_data), float(val * coef))
        )

    risk_drivers = sorted(
        [c for c in contributions if c[1] > 0.05], key=lambda x: x[1], reverse=True
    )
    safe_drivers = sorted([c for c in contributions if c[1] < -0.05], key=lambda x: x[1])

    if prob_pct >= 50.0:
        top = [lbl for lbl, _ in risk_drivers[:2]]
        if top:
            return (
                f"Predicted as Cancelled with {prob_pct:.1f}% probability ({risk_level} Risk). "
                f"Primary risk contributors are {' and '.join(top)}."
            )
        return (
            f"Predicted as Cancelled with {prob_pct:.1f}% probability ({risk_level} Risk) "
            "based on the combined booking characteristics."
        )

    top_safe = [lbl for lbl, _ in safe_drivers[:2]]
    if top_safe:
        return (
            f"Predicted as Not Cancelled ({prob_pct:.1f}% cancellation probability, {risk_level} Risk), "
            f"supported by stabilizing factors such as {' and '.join(top_safe)}."
        )
    return (
        f"Predicted as Not Cancelled ({prob_pct:.1f}% cancellation probability, {risk_level} Risk) "
        "based on the Logistic Regression model."
    )


def predict_booking_cancellation(
    model_bundle: Dict[str, Any], input_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Predict booking status, probability (%), risk level, and short explanation."""
    pipeline: Pipeline = model_bundle["pipeline"]

    input_df = pd.DataFrame(
        [
            {
                "hotel": str(input_data["hotel"]),
                "deposit_type": str(input_data["deposit_type"]),
                "lead_time": float(input_data["lead_time"]),
                "adults": int(input_data["adults"]),
                "total_stay_nights": int(input_data["total_stay_nights"]),
                "previous_cancellations": int(input_data["previous_cancellations"]),
                "adr": float(input_data["adr"]),
            }
        ]
    )[MODEL_FEATURES]

    prob_cancel = float(pipeline.predict_proba(input_df)[0][1])
    pred_class = int(pipeline.predict(input_df)[0])
    prob_pct = prob_cancel * 100.0
    risk_level = classify_risk_level(prob_pct)
    status_label = "Cancelled" if pred_class == 1 else "Not Cancelled"

    explanation = _explain_prediction(
        pipeline=pipeline,
        input_df=input_df,
        input_data=input_data,
        prob_pct=prob_pct,
        risk_level=risk_level,
    )

    return {
        "predicted_class": pred_class,
        "status_label": status_label,
        "probability_pct": prob_pct,
        "risk_level": risk_level,
        "explanation": explanation,
    }
