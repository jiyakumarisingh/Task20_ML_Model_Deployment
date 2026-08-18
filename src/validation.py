from pydantic import BaseModel, Field, ConfigDict


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: float = Field(..., ge=18, le=100)

    employment_type: str = Field(
        ...,
        min_length=1
    )

    education: str = Field(
        ...,
        min_length=1
    )

    annual_income: float = Field(
        ...,
        gt=0
    )

    experience_years: float = Field(
        ...,
        ge=0,
        le=60
    )

    credit_score: float = Field(
        ...,
        ge=300,
        le=900
    )

    existing_loans: int = Field(
        ...,
        ge=0,
        le=20
    )

    def to_dict(self):
        return self.model_dump()