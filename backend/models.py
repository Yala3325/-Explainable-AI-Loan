
from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime

from backend.database import Base


class LoanHistory(Base):
    __tablename__ = "loan_history"

    id = Column(Integer, primary_key=True, index=True)

    no_of_dependents = Column(Integer)
    education = Column(String)
    self_employed = Column(String)

    income_annum = Column(Float)
    loan_amount = Column(Float)
    loan_term = Column(Integer)
    cibil_score = Column(Integer)

    residential_assets_value = Column(Float)
    commercial_assets_value = Column(Float)
    luxury_assets_value = Column(Float)
    bank_asset_value = Column(Float)

    prediction = Column(String)
    approval_probability = Column(Float)
    risk_category = Column(String)

    created_at = Column(DateTime, default=datetime.utcnow)
