
import pandas as pd
import joblib

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "reports" / "lime"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model
model = joblib.load(MODEL_DIR / "best_model.joblib")

# Load processed datasets
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

print("Model loaded successfully!")

# Create LIME explainer
explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=["Rejected", "Approved"],
    mode="classification",
    discretize_continuous=True
)

# Select one test application
sample = X_test.iloc[0]

# Generate explanation
explanation = explainer.explain_instance(
    data_row=sample.values,
    predict_fn=model.predict_proba,
    num_features=min(12, X_train.shape[1])
)

# Save explanation as HTML
explanation.save_to_file(
    str(OUTPUT_DIR / "lime_explanation.html")
)

# Display explanation details
print("\n========== LIME EXPLANATION ==========")

for feature, weight in explanation.as_list():
    print(feature, ":", round(weight, 4))

print("\nPredicted Class:",
      model.predict(sample.to_frame().T)[0])

print("\nLIME explanation completed successfully!")
print("Saved in:", OUTPUT_DIR)
