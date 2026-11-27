
from pathlib import Path
from datetime import datetime
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lime.lime_tabular import LimeTabularExplainer
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import LoanHistory


warnings.filterwarnings("ignore")


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

PREPROCESSOR_PATH = (
    BASE_DIR / "models" / "preprocessor.joblib"
)

TRAIN_DATA_PATH = (
    BASE_DIR / "dataset" / "processed" / "X_train.csv"
)


# =====================================================
# 2. LOAD MODEL AND PREPROCESSOR
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessor file not found: {PREPROCESSOR_PATH}"
    )

model = joblib.load(MODEL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Model loaded successfully.")
print("Preprocessor loaded successfully.")


# =====================================================
# 3. LOAD PREPROCESSED TRAINING DATA
# =====================================================

if not TRAIN_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Training data not found: {TRAIN_DATA_PATH}"
    )

# IMPORTANT:
# X_train.csv ALREADY contains transformed features.
# Do not apply preprocessor.transform() to this file.

X_train = pd.read_csv(TRAIN_DATA_PATH)

X_train_transformed = X_train.to_numpy(dtype=float)

# Use the actual feature names from the CSV.
feature_names = X_train.columns.tolist()

print("Training data loaded successfully.")
print("Training data shape:", X_train_transformed.shape)
print("Number of features:", len(feature_names))

if X_train_transformed.shape[1] != len(feature_names):
    raise ValueError(
        "Training data feature dimension mismatch."
    )

# Validate against the preprocessor's output feature names.
expected_feature_names = list(
    preprocessor.get_feature_names_out()
)

if feature_names != expected_feature_names:
    raise ValueError(
        "Feature names or order in X_train.csv do not match "
        "the preprocessor output.\n"
        f"CSV features: {feature_names}\n"
        f"Expected: {expected_feature_names}"
    )

# =====================================================
# 4. INITIALIZE SHAP AND LIME
# =====================================================

shap_explainer = None
lime_explainer = None

try:

    shap_explainer = shap.TreeExplainer(model)

    print("SHAP explainer initialized successfully.")

except Exception as error:

    print("SHAP initialization warning:", error)


try:

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_transformed,
        feature_names=feature_names,
        mode="classification",
        class_names=["Rejected", "Approved"],
        discretize_continuous=False
    )

    print("LIME explainer initialized successfully.")

except Exception as error:

    print("LIME initialization warning:", error)


# =====================================================
# 5. FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="Explainable AI Loan Approval System",
    description=(
        "Intelligent Loan Approval Decision Support "
        "using Machine Learning, SHAP and LIME."
    ),
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

Base.metadata.create_all(bind=engine)


# =====================================================
# 6. LOAN APPLICATION SCHEMA
# =====================================================

class LoanApplication(BaseModel):

    no_of_dependents: int = Field(ge=0)

    education: str

    self_employed: str

    income_annum: float = Field(ge=0)

    loan_amount: float = Field(ge=0)

    loan_term: float = Field(gt=0)

    cibil_score: float = Field(ge=0)

    residential_assets_value: float = Field(ge=0)

    commercial_assets_value: float = Field(ge=0)

    luxury_assets_value: float = Field(ge=0)

    bank_asset_value: float = Field(ge=0)


# =====================================================
# 7. ORIGINAL INPUT FEATURE ORDER
# =====================================================

INPUT_COLUMNS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]


# =====================================================
# 8. HELPER FUNCTIONS
# =====================================================

def application_to_dataframe(application):

    data = application.model_dump()

    return pd.DataFrame(
        [[data[column] for column in INPUT_COLUMNS]],
        columns=INPUT_COLUMNS
    )


def transform_application(application_df):

    transformed = preprocessor.transform(
        application_df
    )

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=float
    )

    if transformed.shape[1] != len(feature_names):
        raise ValueError(
            "Application feature count does not match "
            "the model training feature count."
        )

    return transformed


def get_approved_class_index():

    classes = list(model.classes_)

    for index, class_value in enumerate(classes):

        value = str(class_value).strip().lower()

        if value in [
            "1",
            "approved",
            "yes",
            "true"
        ]:
            return index

    return len(classes) - 1


def get_prediction_label(prediction):

    value = str(prediction).strip().lower()

    if value in [
        "1",
        "approved",
        "yes",
        "true"
    ]:
        return "Approved"

    if value in [
        "0",
        "rejected",
        "no",
        "false"
    ]:
        return "Rejected"

    return str(prediction)


def get_approval_probability(transformed):

    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(
        transformed
    )[0]

    approved_index = get_approved_class_index()

    return round(
        float(probabilities[approved_index]) * 100,
        2
    )


# =====================================================
# 9. FEATURE NAME MAPPING
# =====================================================

FEATURE_NAME_MAPPING = {

    "num__no_of_dependents":
        "Number of Dependents",

    "num__income_annum":
        "Annual Income",

    "num__loan_amount":
        "Loan Amount",

    "num__loan_term":
        "Loan Term",

    "num__cibil_score":
        "CIBIL Score",

    "num__residential_assets_value":
        "Residential Assets",

    "num__commercial_assets_value":
        "Commercial Assets",

    "num__luxury_assets_value":
        "Luxury Assets",

    "num__bank_asset_value":
        "Bank Assets",

    "cat__education_Graduate":
        "Education",

    "cat__education_Not Graduate":
        "Education",

    "cat__self_employed_No":
        "Self Employment",

    "cat__self_employed_Yes":
        "Self Employment"
}


def get_readable_feature_name(feature):

    feature = str(feature)

    if feature in FEATURE_NAME_MAPPING:
        return FEATURE_NAME_MAPPING[feature]

    feature = feature.replace("num__", "")
    feature = feature.replace("cat__", "")

    return feature.replace("_", " ").title()


# =====================================================
# 10. GET ACTUAL APPLICANT VALUES
# =====================================================

def get_applicant_value(feature, application_df):

    feature = str(feature)

    feature = feature.replace("num__", "")
    feature = feature.replace("cat__", "")

    data = application_df.iloc[0].to_dict()

    # Direct numerical feature.
    if feature in data:
        return data[feature]

    # One-hot encoded categorical feature.
    if feature.startswith("education_"):
        return data.get("education")

    if feature.startswith("self_employed_"):
        return data.get("self_employed")

    return None


def format_feature_value(feature, value):

    if value is None:
        return "Not available"

    feature = str(feature).lower()

    if "education" in feature:
        return str(value)

    if "self_employed" in feature:
        return str(value)

    if any(
        word in feature
        for word in [
            "income",
            "loan_amount",
            "asset"
        ]
    ):
        return f"₹{float(value):,.0f}"

    if "loan_term" in feature:
        return f"{value} years"

    return str(value)


# =====================================================
# 11. SHAP VALUE EXTRACTION
# =====================================================

def extract_shap_values(raw_values):

    approved_index = get_approved_class_index()

    # SHAP can return a list for each model class.
    if isinstance(raw_values, list):

        if len(raw_values) > approved_index:

            values = np.asarray(
                raw_values[approved_index]
            )

        else:

            values = np.asarray(raw_values[-1])

    else:

        values = np.asarray(raw_values)

    # Handle SHAP Explanation objects.
    if hasattr(values, "values"):
        values = np.asarray(values.values)

    # Common shape:
    # (samples, features, classes)
    if values.ndim == 3:

        values = values[
            0,
            :,
            approved_index
        ]

    # Common shape:
    # (samples, features)
    elif values.ndim == 2:

        values = values[0]

    # Final shape:
    # (features,)
    values = np.asarray(
        values,
        dtype=float
    ).flatten()

    return values


# =====================================================
# 12. GENERATE SHAP EXPLANATION
# =====================================================

def generate_shap_explanation(
    transformed,
    application_df
):

    if shap_explainer is None:
        return []

    try:

        raw_values = shap_explainer.shap_values(
            transformed
        )

        shap_values = extract_shap_values(
            raw_values
        )

        if len(shap_values) != len(feature_names):

            print(
                "SHAP feature count mismatch:",
                len(shap_values),
                len(feature_names)
            )

            return []

        explanation = []

        for index, contribution in enumerate(shap_values):

            feature = feature_names[index]

            applicant_value = get_applicant_value(
                feature,
                application_df
            )

            explanation.append({

                "feature": feature,

                "feature_name":
                    get_readable_feature_name(feature),

                "value":
                    format_feature_value(
                        feature,
                        applicant_value
                    ),

                "contribution":
                    float(contribution),

                "importance":
                    float(contribution)

            })

        explanation.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True
        )

        return explanation[:10]

    except Exception as error:

        print("SHAP explanation error:", error)

        return []


# =====================================================
# 13. GENERATE LIME EXPLANATION
# =====================================================

def generate_lime_explanation(
    transformed,
    application_df
):

    if lime_explainer is None:
        return []

    try:

        def prediction_function(data):

            return model.predict_proba(data)

        approved_index = get_approved_class_index()

        lime_result = lime_explainer.explain_instance(

            data_row=np.asarray(
                transformed[0]
            ),

            predict_fn=prediction_function,

            labels=[approved_index],

            num_features=10

        )

        explanation_items = lime_result.as_list(
            label=approved_index
        )

        result = []

        for feature, contribution in explanation_items:

            result.append({

                "feature": str(feature),

                "feature_name":
                    get_readable_feature_name(feature),

                "value":
                    "See feature condition",

                "contribution":
                    float(contribution),

                "importance":
                    float(contribution)

            })

        return result

    except Exception as error:

        print("LIME explanation error:", error)

        return []


# =====================================================
# 14. GENERATE HUMAN-READABLE DECISION REASONS
# =====================================================

def generate_decision_reasons(
    shap_items,
    prediction_label
):

    positive_factors = []

    negative_factors = []

    for item in shap_items:

        contribution = item["contribution"]

        reason = {

            "feature": item["feature"],

            "feature_name": item["feature_name"],

            "value": item["value"],

            "contribution": contribution

        }

        if contribution > 0:

            positive_factors.append(reason)

        elif contribution < 0:

            negative_factors.append(reason)

    return {

        "prediction": prediction_label,

        "positive_factors": positive_factors,

        "negative_factors": negative_factors,

        "interpretation": (
            "Positive SHAP contributions support the Approved "
            "class, while negative SHAP contributions oppose "
            "the Approved class. These contributions explain "
            "the model output and do not independently establish "
            "the final decision."
        )

    }


# =====================================================
# 15. ROOT ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {

        "message":
            "Explainable AI Loan Approval API is running",

        "status": "success",

        "version": "2.0"

    }


# =====================================================
# 16. HEALTH ENDPOINT
# =====================================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded": model is not None,

        "preprocessor_loaded": preprocessor is not None,

        "shap_available": shap_explainer is not None,

        "lime_available": lime_explainer is not None,

        "training_data_shape":
            list(X_train_transformed.shape)

    }


# =====================================================
# 17. LOAN PREDICTION ENDPOINT
# =====================================================

@app.post("/predict")
def predict_loan(

    application: LoanApplication,

    db: Session = Depends(get_db)

):

    try:

        application_df = application_to_dataframe(
            application
        )

        transformed = transform_application(
            application_df
        )

        prediction = model.predict(
            transformed
        )[0]

        prediction_label = get_prediction_label(
            prediction
        )

        probability = get_approval_probability(
            transformed
        )

        history_record = LoanHistory(

            prediction=prediction_label,

            cibil_score=application.cibil_score,

            income_annum=application.income_annum,

            loan_amount=application.loan_amount,

            loan_term=application.loan_term,

            created_at=datetime.now()

        )

        db.add(history_record)

        db.commit()

        db.refresh(history_record)

        return {

            "success": True,

            "prediction": prediction_label,

            "probability": probability,

            "record_id": history_record.id,

            "message":
                f"Loan application {prediction_label.lower()}."

        }

    except Exception as error:

        db.rollback()

        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# 18. EXPLAINABILITY ENDPOINT
# =====================================================

@app.post("/explain")
def explain_loan(
    application: LoanApplication
):

    try:

        application_df = application_to_dataframe(
            application
        )

        transformed = transform_application(
            application_df
        )

        prediction = model.predict(
            transformed
        )[0]

        prediction_label = get_prediction_label(
            prediction
        )

        shap_items = generate_shap_explanation(
            transformed,
            application_df
        )

        lime_items = generate_lime_explanation(
            transformed,
            application_df
        )

        if not shap_items and not lime_items:

            raise HTTPException(

                status_code=503,

                detail=(
                    "SHAP and LIME explanations "
                    "are currently unavailable."
                )

            )

        decision_reasons = generate_decision_reasons(
            shap_items,
            prediction_label
        )

        return {

            "success": True,

            "prediction": prediction_label,

            "shap_explanation": shap_items,

            "lime_explanation": lime_items,

            "decision_reasons": decision_reasons,

            "message":
                "Loan decision explanation generated successfully."

        }

    except HTTPException:
        raise

    except Exception as error:

        print("Explainability error:", error)

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# 19. GET PREDICTION HISTORY
# =====================================================

@app.get("/history")
def get_history(

    db: Session = Depends(get_db)

):

    try:

        records = (

            db.query(LoanHistory)

            .order_by(LoanHistory.id.desc())

            .all()

        )

        return [

            {

                "id": record.id,

                "prediction": record.prediction,

                "cibil_score": record.cibil_score,

                "income_annum": record.income_annum,

                "loan_amount": record.loan_amount,

                "loan_term": record.loan_term,

                "created_at": (

                    record.created_at.isoformat()

                    if record.created_at

                    else None

                )

            }

            for record in records

        ]

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# 20. DELETE SINGLE HISTORY RECORD
# =====================================================

@app.delete("/history/{record_id}")
def delete_history_record(

    record_id: int,

    db: Session = Depends(get_db)

):

    record = (

        db.query(LoanHistory)

        .filter(LoanHistory.id == record_id)

        .first()

    )

    if not record:

        raise HTTPException(

            status_code=404,

            detail="History record not found."

        )

    db.delete(record)

    db.commit()

    return {

        "success": True,

        "message":
            "History record deleted successfully."

    }


# =====================================================
# 21. DELETE ALL HISTORY
# =====================================================

@app.delete("/history")
def delete_all_history(

    db: Session = Depends(get_db)

):

    try:

        db.query(LoanHistory).delete()

        db.commit()

        return {

            "success": True,

            "message":
                "All prediction history deleted successfully."

        }

    except Exception as error:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================================
# 22. ANALYTICS ENDPOINT
# =====================================================

@app.get("/analytics")
def get_analytics(

    db: Session = Depends(get_db)

):

    try:

        records = db.query(LoanHistory).all()

        total = len(records)

        approved = sum(

            1 for record in records

            if str(record.prediction).strip().lower()
            == "approved"

        )

        rejected = total - approved

        approval_rate = (

            round(
                (approved / total) * 100,
                2
            )

            if total > 0

            else 0

        )

        rejection_rate = (

            round(
                (rejected / total) * 100,
                2
            )

            if total > 0

            else 0

        )

        return {

            "total_applications": total,

            "approved": approved,

            "rejected": rejected,

            "approval_rate": approval_rate,

            "rejection_rate": rejection_rate,

            "prediction_distribution": [

                {
                    "name": "Approved",
                    "value": approved
                },

                {
                    "name": "Rejected",
                    "value": rejected
                }

            ]

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
