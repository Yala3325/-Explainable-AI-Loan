
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    false_positive_rate,
    false_negative_rate
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "fairness"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Clean text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Convert target labels
df["loan_status"] = df["loan_status"].str.lower()

df["loan_status"] = df["loan_status"].map({
    "approved": 1,
    "rejected": 0
})

if df["loan_status"].isnull().any():
    raise ValueError("Unexpected loan_status values found!")

df = df.drop_duplicates().copy()

# Separate features and target
X = df.drop(
    columns=["loan_status", "loan_id"],
    errors="ignore"
)

y = df["loan_status"].astype(int)

# Recreate the same test split used during preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load preprocessing pipeline and trained model
preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.joblib"
)

model = joblib.load(
    MODEL_DIR / "best_model.joblib"
)

# Transform original test features
X_test_processed = preprocessor.transform(X_test)

# Generate predictions
y_pred = model.predict(X_test_processed)

print("Model and data loaded successfully!")
print("Test records:", len(y_test))

# Define evaluation metrics
metrics = {
    "accuracy": accuracy_score,
    "approval_prediction_rate": selection_rate,
    "false_positive_rate": false_positive_rate,
    "false_negative_rate": false_negative_rate
}

# Analyze education groups
for feature in ["education", "self_employed"]:

    print("\n================================")
    print("FAIRNESS ANALYSIS:", feature)
    print("================================")

    group_data = X_test[feature].reset_index(drop=True)

    metric_frame = MetricFrame(
        metrics=metrics,
        y_true=y_test.reset_index(drop=True),
        y_pred=y_pred,
        sensitive_features=group_data
    )

    print("\nOverall Metrics:")
    print(metric_frame.overall)

    print("\nGroup-wise Metrics:")
    print(metric_frame.by_group)

    # Save group-wise results
    output_file = REPORT_DIR / f"{feature}_fairness.csv"

    metric_frame.by_group.to_csv(output_file)

    print("\nSaved:", output_file)

print("\nFairness analysis completed successfully!")
