"""
Predictive Modeling Module

This module builds and evaluates machine learning models for sentiment prediction.
Production-safe version with column validation and automatic message detection.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt


# ✅ Helper — Detect message column automatically
def _detect_message_column(df):
    possible_cols = ["message", "text", "comment", "feedback"]

    for col in possible_cols:
        if col in df.columns:
            return col

    raise ValueError(
        f"No message column found. Expected one of {possible_cols}, got {list(df.columns)}"
    )


# ✅ Helper — Validate required columns
def _validate_columns(df):
    required = ["employee_id", "date", "sentiment_score"]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


# ✅ FEATURE ENGINEERING
def prepare_features(df):
    """
    Prepare features for predictive modeling.

    Features:
    - message_frequency
    - avg_message_length
    - avg_word_count

    Target:
    - monthly_sentiment_score
    """

    df = df.copy()

    # Validate columns
    _validate_columns(df)

    # Detect message column safely
    msg_col = _detect_message_column(df)

    # Ensure datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop bad rows
    df = df.dropna(subset=["employee_id", "date", "sentiment_score"])

    df["year_month"] = df["date"].dt.to_period("M")

    # Text features
    df[msg_col] = df[msg_col].astype(str)

    df["message_length"] = df[msg_col].str.len()
    df["word_count"] = df[msg_col].str.split().str.len()

    # Aggregate
    features = (
        df.groupby(["employee_id", "year_month"])
        .agg(
            message_frequency=(msg_col, "count"),
            avg_message_length=("message_length", "mean"),
            avg_word_count=("word_count", "mean"),
            monthly_sentiment_score=("sentiment_score", "sum"),
        )
        .reset_index()
    )

    return features


# ✅ MODEL BUILDING
def build_linear_regression_model(features_df, test_size=0.2, random_state=42):

    if len(features_df) < 10:
        raise ValueError(
            "Dataset too small for modeling. Need at least 10 rows."
        )

    X = features_df[
        ["message_frequency", "avg_message_length", "avg_word_count"]
    ]

    y = features_df["monthly_sentiment_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    results = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "train_r2": r2_score(y_train, y_train_pred),
        "test_r2": r2_score(y_test, y_test_pred),
        "train_mse": mean_squared_error(y_train, y_train_pred),
        "test_mse": mean_squared_error(y_test, y_test_pred),
        "train_mae": mean_absolute_error(y_train, y_train_pred),
        "test_mae": mean_absolute_error(y_test, y_test_pred),
        "intercept": model.intercept_,
        "coefficients": pd.DataFrame(
            {
                "feature": X.columns,
                "coefficient": model.coef_,
            }
        ).sort_values("coefficient", ascending=False),
    }

    return results


# ✅ VISUALIZATION
def plot_model_performance(results, save_path=None):

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Training
    axes[0, 0].scatter(
        results["y_train"], results["y_train_pred"], alpha=0.6
    )
    axes[0, 0].plot(
        [results["y_train"].min(), results["y_train"].max()],
        [results["y_train"].min(), results["y_train"].max()],
        linestyle="--",
    )
    axes[0, 0].set_title(f"Training (R²={results['train_r2']:.3f})")

    # Testing
    axes[0, 1].scatter(
        results["y_test"], results["y_test_pred"], alpha=0.6
    )
    axes[0, 1].plot(
        [results["y_test"].min(), results["y_test"].max()],
        [results["y_test"].min(), results["y_test"].max()],
        linestyle="--",
    )
    axes[0, 1].set_title(f"Testing (R²={results['test_r2']:.3f})")

    # Residuals
    residuals = results["y_train"] - results["y_train_pred"]
    axes[1, 0].scatter(results["y_train_pred"], residuals, alpha=0.6)
    axes[1, 0].axhline(0, linestyle="--")
    axes[1, 0].set_title("Residuals")

    # Coefficients
    coef_df = results["coefficients"]
    axes[1, 1].barh(coef_df["feature"], coef_df["coefficient"])
    axes[1, 1].set_title("Feature Importance")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


# ✅ MODEL INTERPRETATION
def interpret_model(results):

    lines = []
    lines.append("=" * 70)
    lines.append("LINEAR REGRESSION MODEL INTERPRETATION")
    lines.append("=" * 70)
    lines.append("")

    equation = f"Sentiment = {results['intercept']:.3f}"

    for _, row in results["coefficients"].iterrows():
        equation += f" + ({row['coefficient']:.3f} × {row['feature']})"

    lines.append("Model Equation:")
    lines.append(equation)
    lines.append("")

    lines.append("Performance:")
    lines.append(f"Train R²: {results['train_r2']:.4f}")
    lines.append(f"Test R²:  {results['test_r2']:.4f}")
    lines.append(f"Test MAE: {results['test_mae']:.4f}")
    lines.append("")

    lines.append("Insights:")

    for _, row in results["coefficients"].iterrows():
        impact = "increases" if row["coefficient"] > 0 else "decreases"

        lines.append(
            f"• {row['feature']} {impact} sentiment "
            f"(coef={row['coefficient']:.3f})"
        )

    return "\n".join(lines)
