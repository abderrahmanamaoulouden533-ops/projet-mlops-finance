from pydantic import BaseModel, Field


class ModelInput(BaseModel):
    """Input du modèle HAR-X (HAR + VIX).

    Seul `vix` est obligatoire. Si `rv_lag0` est fourni, il écrase la
    valeur calculée automatiquement depuis les dernières données
    (mode 'scénario expert' / what-if).
    """
    vix: float = Field(..., ge=0, le=200, description="Niveau du VIX")
    rv_lag0: float | None = Field(
        None, ge=0, le=5,
        description="Override optionnel de la volatilité réalisée à t (what-if)",
    )


class AllocationInput(BaseModel):
    budget: float = Field(..., gt=0, description="Budget en USD")
    risk_profile: str = Field(..., description="conservative, moderate ou aggressive")

class ChatInput(BaseModel):
    message: str = Field(..., description="Question de l'utilisateur pour l'assistant")