from pydantic import BaseModel, Field

class ModelInput(BaseModel):
    gspc: float = Field(..., description="Rendement log S&P 500")
    gold: float = Field(..., description="Rendement log Or")
    eurusd: float = Field(..., description="Rendement log EUR/USD")
    btc: float = Field(..., description="Rendement log Bitcoin")
    oil: float = Field(..., description="Rendement log Petrole")
    fchi: float = Field(..., description="Rendement log CAC 40")
    usdjpy: float = Field(..., description="Rendement log USD/JPY")
    eth: float = Field(..., description="Rendement log Ethereum")
    masi: float = Field(..., description="Rendement log MASI")
    vix: float = Field(..., description="Niveau du VIX")
    treasury: float = Field(..., description="Taux 10 ans US")
    sentiment: float = Field(..., description="Score de sentiment (-1 a 1)")

class AllocationInput(BaseModel):
    budget: float = Field(..., description="Budget en USD")
    risk_profile: str = Field(..., description="conservative, moderate ou aggressive")
