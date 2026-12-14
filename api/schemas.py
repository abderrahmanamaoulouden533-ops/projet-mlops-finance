from pydantic import BaseModel, Field

class ModelInput(BaseModel):
    vix: float | None = Field(None, ge=0, le=200)
    rv_lag0: float | None = Field(None, ge=0, le=5)

class AllocationInput(BaseModel):
    budget: float = Field(..., gt=0)
    risk_profile: str = Field(...)

class ChatInput(BaseModel):
    message: str = Field(...)

class RiskInput(BaseModel):
    budget: float = Field(..., gt=0)
    confidence_level: float = Field(0.95, gt=0, lt=1)
