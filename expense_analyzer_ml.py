import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report


# =========================
# 1) CONFIG (EDIT THESE)
# =========================
INPUT_CSV = r"C:\Users\anwar\OneDrive\Desktop\expenses.csv"
OUTPUT_DIR = r"C:\Users\anwar\OneDrive\Desktop\expense_output"

# Overspend label rule (for classification training):
# We'll label a month as "overspend=1" if monthly total > (mean + 0.5 * std)
OVR_STD_MULTIPLIER = 0.5

# =========================
# 2) HELPERS
# =========================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def parse_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    # Basic cleaning
    df = df.copy()

    # Ensure required columns exist
    required = ["date", "category", "amount"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Convert amount to numeric
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    # Drop rows with invalid date/amount/category
    df["category"] = df["category"].astype(str).str.strip()
    df = df.dropna(subset=["date", "amount"])
    df = df[df["amount"] > 0]
    df = df[df["category"] != ""]

    # Add derived features (useful for analysis + ML)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["day_of_week"] = df["date"].dt.dayofweek  # Mon=0 ... Sun=6

    return df

def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    monthly = df.groupby("year_month", as_index=False)["amount"].sum()
    monthly = monthly.rename(columns={"amount": "monthly_total"})
    monthly["year_month_period"] = pd.PeriodIndex(monthly["year_month"], freq="M")
    monthly = monthly.sort_values("year_month_period").drop(columns=["year_month_period"])
    return monthly

def build_category_monthly(df: pd.DataFrame) -> pd.DataFrame:
    # Category contribution per month (pivot)
    cat_month = df.pivot_table(
        index="year_month",
        columns="category",
        values="amount",
        aggfunc="sum",
        fill_value=0.0
    ).reset_index()
    return cat_month

def make_ml_table(monthly: pd.DataFrame, cat_month: pd.DataFrame) -> pd.DataFrame:
    # Merge monthly totals with per-category totals
    ml_df = pd.merge(monthly, cat_month, on="year_month", how="left").fillna(0.0)

    # Convert year_month to numeric features
    period = pd.PeriodIndex(ml_df["year_month"], freq="M")
    ml_df["year"] = period.year
    ml_df["month"] = period.month

    # Lag features (previous month spending)
    ml_df["prev_total"] = ml_df["monthly_total"].shift(1)
    ml_df["prev_total"] = ml_df["prev_total"].fillna(ml_df["monthly_total"].mean())

    # Rolling mean (trend)
    ml_df["rolling_3_mean"] = ml_df["monthly_total"].rolling(3).mean()
    ml_df["rolling_3_mean"] = ml_df["rolling_3_mean"].fillna(ml_df["monthly_total"].mean())

    # Overspend label for classification
    mean_total = ml_df["monthly_total"].mean()
    std_total = ml_df["monthly_total"].std(ddof=0) if len(ml_df) > 1 else 0.0
    threshold = mean_total + (OVR_STD_MULTIPLIER * std_total)
    ml_df["overspend_label"] = (ml_df["monthly_total"] > threshold).astype(int)

    return ml_df, threshold

# =========================
# 3) MAIN
# =========================
def main():
    ensure_dir(OUTPUT_DIR)

    # Load
    df_raw = pd.read_csv(INPUT_CSV)

    # Clean + feature engineering
    df = parse_and_clean(df_raw)

    # Save cleaned file
    cleaned_path = os.path.join(OUTPUT_DIR, "expenses_cleaned.csv")
    df.to_csv(cleaned_path, index=False)

    # Summaries
    monthly = build_monthly_summary(df)
    cat_month = build_category_monthly(df)

    monthly_path = os.path.join(OUTPUT_DIR, "monthly_summary.csv")
    monthly.to_csv(monthly_path, index=False)

    cat_month_path = os.path.join(OUTPUT_DIR, "category_monthly.csv")
    cat_month.to_csv(cat_month_path, index=False)

    # ML table
    ml_df, overspend_threshold = make_ml_table(monthly, cat_month)

    # -------------------------
    # A) Regression: predict next month's total
    # -------------------------
    feature_cols = [c for c in ml_df.columns if c not in ["year_month", "monthly_total", "overspend_label"]]
    X = ml_df[feature_cols]
    y_reg = ml_df["monthly_total"]

    # Train regression model
    reg_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    # Use train/test if enough months; otherwise train on all
    if len(ml_df) >= 6:
        X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.25, random_state=42)
        reg_model.fit(X_train, y_train)
        pred_test = reg_model.predict(X_test)
        mae = mean_absolute_error(y_test, pred_test)
    else:
        reg_model.fit(X, y_reg)
        mae = None

    # Predict next month by copying last row and incrementing month
    last = ml_df.iloc[-1].copy()
    next_year = int(last["year"])
    next_month = int(last["month"]) + 1
    if next_month == 13:
        next_month = 1
        next_year += 1

    next_row = last.copy()
    next_row["year"] = next_year
    next_row["month"] = next_month
    next_row["prev_total"] = float(last["monthly_total"])
    next_row["rolling_3_mean"] = float(ml_df["monthly_total"].tail(3).mean())

    # IMPORTANT: for category features, we keep last month's category pattern
    # (beginner-safe approach; later you can improve this)
    next_X = pd.DataFrame([next_row[feature_cols].values], columns=feature_cols)
    next_total_pred = float(reg_model.predict(next_X)[0])

    # -------------------------
    # B) Classification: overspend risk (next month)
    # -------------------------
    y_clf = ml_df["overspend_label"]

    # If only one class exists, classification can't train properly
    clf_ready = (y_clf.nunique() >= 2)

    if clf_ready:
        clf_model = LogisticRegression(max_iter=5000)
        clf_model.fit(X, y_clf)

        overspend_prob = float(clf_model.predict_proba(next_X)[0][1])
        overspend_pred = int(clf_model.predict(next_X)[0])

        # Quick training accuracy (on same data; ok for demo)
        train_pred = clf_model.predict(X)
        clf_acc = float(accuracy_score(y_clf, train_pred))
        clf_rep = classification_report(y_clf, train_pred)
    else:
        overspend_prob = None
        overspend_pred = None
        clf_acc = None
        clf_rep = "Not enough variation in data to train a classifier (need more months)."

    # -------------------------
    # Insights
    # -------------------------
    total_spend = float(df["amount"].sum())
    top_categories = df.groupby("category")["amount"].sum().sort_values(ascending=False).head(5)

    # Plot monthly trend
    plt.figure()
    plt.plot(monthly["year_month"], monthly["monthly_total"], marker="o")
    plt.xticks(rotation=45, ha="right")
    plt.title("Monthly Total Spending")
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "monthly_trend.png")
    plt.savefig(plot_path)
    plt.close()

    # Write report
    report_path = os.path.join(OUTPUT_DIR, "report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("EXPENSE ANALYZER REPORT\n")
        f.write("======================\n\n")

        f.write(f"Rows in cleaned data: {len(df)}\n")
        f.write(f"Total spend (all time): {total_spend:.2f}\n\n")

        f.write("Top 5 categories by spend:\n")
        for cat, amt in top_categories.items():
            f.write(f"  - {cat}: {amt:.2f}\n")
        f.write("\n")

        f.write("Monthly totals:\n")
        for _, row in monthly.iterrows():
            f.write(f"  - {row['year_month']}: {row['monthly_total']:.2f}\n")
        f.write("\n")

        f.write("ML (Regression) - Next month total prediction:\n")
        f.write(f"  Predicted next month total: {next_total_pred:.2f}\n")
        if mae is not None:
            f.write(f"  Test MAE (lower is better): {mae:.2f}\n")
        else:
            f.write("  MAE not computed (not enough months for a proper split).\n")
        f.write("\n")

        f.write("ML (Classification) - Overspend risk:\n")
        f.write(f"  Overspend label rule threshold: {overspend_threshold:.2f}\n")
        if overspend_pred is not None:
            f.write(f"  Predicted overspend (0/1): {overspend_pred}\n")
            f.write(f"  Overspend probability (0 to 1): {overspend_prob:.3f}\n")
            f.write(f"  Training accuracy (demo): {clf_acc:.3f}\n\n")
            f.write("Classification report:\n")
            f.write(clf_rep + "\n")
        else:
            f.write("  Not enough data variety to train classifier.\n")
            f.write("  Add more months of expenses to create overspend/non-overspend examples.\n")
            f.write("  " + clf_rep + "\n")
        f.write("\n")

        f.write(f"Outputs saved in: {OUTPUT_DIR}\n")
        f.write(f"- Cleaned CSV: expenses_cleaned.csv\n")
        f.write(f"- Monthly summary: monthly_summary.csv\n")
        f.write(f"- Category monthly pivot: category_monthly.csv\n")
        f.write(f"- Plot: monthly_trend.png\n")

    print("Done!")
    print("Outputs saved in:", OUTPUT_DIR)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
