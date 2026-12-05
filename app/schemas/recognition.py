from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    success: bool = True
    label: str
    class_id: int
    confidence: float = Field(ge=0, le=1)
