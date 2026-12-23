from pydantic import BaseModel, Field


class AnalyzeResponse(BaseModel):
    request_id: str
    candidate_name: str | None = None
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    usage: dict[str, int]
    estimated_cost_usd: float
