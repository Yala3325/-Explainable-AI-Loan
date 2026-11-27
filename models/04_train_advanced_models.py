
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Load processed data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Define advanced models
models = {
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss"
    ),

    "CatBoost": CatBoostClassifier(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        verbose=0,
        random_seed=42
    )
}

results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    })

    filename = name.lower() + ".joblib"
    joblib.dump(model, MODEL_DIR / filename)

    print("Accuracy:", round(
        accuracy_score(y_test, predictions) * 100, 2
    ), "%")

# Save advanced model results
advanced_df = pd.DataFrame(results)

advanced_df.to_csv(
    REPORT_DIR / "advanced_model_comparison.csv",
    index=False
)

# Combine with previous model results
previous_file = REPORT_DIR / "model_comparison.csv"

if previous_file.exists():

    previous_df = pd.read_csv(previous_file)

    combined_df = pd.concat(
        [previous_df, advanced_df],
        ignore_index=True
    )

else:
    combined_df = advanced_df

combined_df = combined_df.sort_values(
    by="F1 Score",
    ascending=False
)

combined_df.to_csv(
    REPORT_DIR / "final_model_comparison.csv",
    index=False
)

# Save best model from all five
best_name = combined_df.iloc[0]["Model"]

best_model = joblib.load(
    MODEL_DIR / (
        best_name.lower().replace(" ", "_") + ".joblib"
    )
)

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(combined_df.to_string(index=False))

print("\nBest Model:", best_name)
print("Advanced model training completed!")

