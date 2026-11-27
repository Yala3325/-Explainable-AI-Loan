
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    false_positive_rate,
    false_negative_rate,
    demographic_parity_difference,
    equalized_odds_difference
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "fairness"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD AND CLEAN DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

df["loan_status"] = df["loan_status"].str.lower()

df["loan_status"] = df["loan_status"].map({
    "approved": 1,
    "rejected": 0
})

if df["loan_status"].isnull().any():
    raise ValueError("Unexpected loan_status values found!")

df = df.drop_duplicates().copy()

# ==========================================
# SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(
    columns=["loan_status", "loan_id"],
    errors="ignore"
)

y = df["loan_status"].astype(int)

# ==========================================
# RECREATE ORIGINAL TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.joblib"
)

model = joblib.load(
    MODEL_DIR / "best_model.joblib"
)

# ==========================================
# PREDICTIONS
# ==========================================

X_test_processed = preprocessor.transform(X_test)

y_pred = model.predict(X_test_processed)

print("\nModel and data loaded successfully!")
print("Test records:", len(y_test))
print("Test accuracy:", round(
    accuracy_score(y_test, y_pred) * 100, 2
), "%")

# ==========================================
# FAIRNESS METRICS
# ==========================================

metrics = {
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "false_positive_rate": false_positive_rate,
    "false_negative_rate": false_negative_rate
}

summary_results = []

# ==========================================
# GROUP-WISE ANALYSIS
# ==========================================

for feature in ["education", "self_employed"]:

    print("\n================================")
    print("FAIRNESS ANALYSIS:", feature)
    print("================================")

    sensitive_features = X_test[feature]

    metric_frame = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )

    print("\nOverall Metrics:")
    print(metric_frame.overall)

    print("\nGroup-wise Metrics:")
    print(metric_frame.by_group)

    # Save group-wise metrics
    output_file = REPORT_DIR / f"{feature}_fairness.csv"

    metric_frame.by_group.to_csv(output_file)

    print("\nSaved:", output_file)

    # Demographic parity difference
    dp_difference = demographic_parity_difference(
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )

    # Equalized odds difference
    eo_difference = equalized_odds_difference(
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )

    print("\nDemographic Parity Difference:",
          round(dp_difference, 4))

    print("Equalized Odds Difference:",
          round(eo_difference, 4))

    summary_results.append({
        "sensitive_feature": feature,
        "demographic_parity_difference": dp_difference,
        "equalized_odds_difference": eo_difference
    })

# ==========================================
# SAVE OVERALL FAIRNESS SUMMARY
# ==========================================

summary_df = pd.DataFrame(summary_results)

summary_path = REPORT_DIR / "fairness_summary.csv"

summary_df.to_csv(summary_path, index=False)

print("\n================================")
print("FAIRNESS ANALYSIS COMPLETED")
print("================================")

print(summary_df)

print("\nSummary saved:", summary_path)
