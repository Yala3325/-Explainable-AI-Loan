
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "reports" / "shap"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the trained best model
model = joblib.load(MODEL_DIR / "best_model.joblib")

# Load processed data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

print("Model loaded successfully!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Select a small sample for explanations
background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

explain_data = X_test.iloc[:100]

# Create SHAP explainer
explainer = shap.Explainer(model, background)

# Calculate SHAP values
shap_values = explainer(explain_data)

print("SHAP values calculated successfully!")

# Global feature importance plot
shap.plots.bar(
    shap_values,
    max_display=12,
    show=False
)

plt.title("SHAP Global Feature Importance")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# SHAP summary plot
shap.plots.beeswarm(
    shap_values,
    max_display=12,
    show=False
)

plt.title("SHAP Summary Plot")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Individual prediction explanation
shap.plots.waterfall(
    shap_values[0],
    max_display=12,
    show=False
)

plt.title("Individual Loan Prediction Explanation")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP explanation completed!")
print("Graphs saved in:", OUTPUT_DIR)
