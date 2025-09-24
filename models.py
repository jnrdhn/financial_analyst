from pydantic import BaseModel
from typing import List, Optional

class ForecastRequest(BaseModel):
    task: str

class FinancialTrend(BaseModel):
    metric: str
    trend: str # e.g., "Positive Growth", "Margin Pressure"
    justification: str

class ForecastResponse(BaseModel):
    overall_outlook: str # e.g., "Cautiously Optimistic", "Stable", "Challenging"
    key_financial_trends: List[FinancialTrend]
    management_summary: str
    risks: List[str]
    opportunities: List[str]