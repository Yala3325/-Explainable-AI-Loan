
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# 2. LOAD DATASET
# ---------------------------------------

df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns.str.strip().str.lower().str.replace(" ", "_")
)

print("Original Dataset Shape:", df.shape)

# Clean text values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# ---------------------------------------
# 3. HANDLE TARGET VARIABLE
# ---------------------------------------

if "loan_status" not in df.columns:
    raise ValueError("loan_status column not found!")

df["loan_status"] = df["loan_status"].str.lower()

target_mapping = {
    "approved": 1,
    "rejected": 0
}

df["loan_status"] = df["loan_status"].map(target_mapping)

if df["loan_status"].isnull().any():
    raise ValueError("Unexpected or missing loan_status values!")

# ---------------------------------------
# 4. REMOVE DUPLICATES
# ---------------------------------------

df = df.drop_duplicates().copy()

# ---------------------------------------
# 5. SEPARATE FEATURES AND TARGET
# ---------------------------------------

X = df.drop(columns=["loan_status", "loan_id"], errors="ignore")
y = df["loan_status"].astype(int)

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Features:", numeric_features)
print("\nCategorical Features:", categorical_features)

# ---------------------------------------
# 6. TRAIN-TEST SPLIT
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ---------------------------------------
# 7. NUMERICAL PREPROCESSING
# ---------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# ---------------------------------------
# 8. CATEGORICAL PREPROCESSING
# ---------------------------------------

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# ---------------------------------------
# 9. COMBINE PREPROCESSING
# ---------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ],
    remainder="drop"
)

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data without fitting again
X_test_processed = preprocessor.transform(X_test)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# ---------------------------------------
# 10. SAVE PROCESSED DATA
# ---------------------------------------

train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

train_df.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

# Save preprocessing pipeline
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

# ---------------------------------------
# 11. FINAL SUMMARY
# ---------------------------------------

print("\n========== PREPROCESSING SUMMARY ==========")

print("Original Features:", X.shape[1])
print("Processed Features:", X_train_processed.shape[1])

print("Training Shape:", X_train_processed.shape)
print("Testing Shape:", X_test_processed.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nProcessed files saved successfully!")
print("Preprocessing completed!")
