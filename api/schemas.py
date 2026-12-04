from pydantic import BaseModel, Field

class ModelInput(BaseModel):
    gspc: float = Field(..., description="Rendement log S&P 500")
    gold: float = Field(..., description="Rendement log Or")
    eurusd: float = Field(..., description="Rendement log EUR/USD")
    btc: float = Field(..., description="Rendement log Bitcoin")
    oil: float = Field(..., description="Rendement log Petrole")
