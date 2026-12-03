from pydantic import BaseModel, Field
from typing import List

class PatientRiskAssessment(BaseModel):
    risk_prediction: int = Field(
        description="Predicted reaction class: 0 or 1"
    )
    risk_level: str = Field(
        description="Predicted risk category"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model prediction confidence"
    )

class GuidelineReference(BaseModel):
    content: str = Field(
        description="Relevant retrieved guideline information"
    )

class PatientSafetyReport(BaseModel):
    patient_id: str
    risk_assessment: PatientRiskAssessment
    patient_summary: str
    safety_observations: List[str]
    guideline_references: List[GuidelineReference]
    recommendations: List[str]
    disclaimer: str = Field(
        description="Educational prototype disclaimer"
    )
