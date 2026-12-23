import os
import sys
import uuid
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

BASE_DIR = Path(__file__).resolve().parent
TASK_1_DIR = BASE_DIR.parent / "task_1_analyzer_api"

for p in (str(BASE_DIR), str(TASK_1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

for env_path in (TASK_1_DIR / ".env", BASE_DIR / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

from extractors import read_upload_text
from llm_client import LLMClientError, call_gemini_json
from middleware import ResilienceMiddleware
from schemas import AnalyzeResponse

app = FastAPI(title="AI Resume Analyzer API (Resilient)", version="2.0.0")
app.add_middleware(ResilienceMiddleware)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    input_rate = float(os.getenv("INPUT_COST_PER_1M", "0.10"))
    output_rate = float(os.getenv("OUTPUT_COST_PER_1M", "0.40"))
    cost = (prompt_tokens / 1_000_000) * input_rate + (completion_tokens / 1_000_000) * output_rate
    return round(cost, 6)


@app.exception_handler(LLMClientError)
async def llm_error_handler(request: Request, exc: LLMClientError):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.code,
            "message": exc.message,
            "request_id": request_id,
        },
        headers={"X-Request-ID": request_id},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "api_key_configured": str(bool(os.getenv("GEMINI_API_KEY"))).lower(),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
    request: Request,
    job_description: str = Form(..., min_length=10),
    resume_text: str | None = Form(default=None),
    resume_file: UploadFile | None = File(default=None),
) -> AnalyzeResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    if resume_file is not None and (resume_file.filename or "").strip():
        text = await read_upload_text(resume_file)
    elif resume_text and resume_text.strip():
        text = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide resume_file or resume_text.")

    prompt = (
        "Analyze the resume against the job description. "
        "Return ONLY valid JSON with these exact keys: "
        "candidate_name (string or null), score (integer 0-100), "
        "matched_skills (list of strings), missing_skills (list of strings), reasoning (string).\n\n"
        f"Job Description:\n{job_description}\n\n"
        f"Resume:\n{text}"
    )

    llm_res = call_gemini_json(prompt)
    parsed = llm_res.data

    return AnalyzeResponse(
        request_id=request_id,
        candidate_name=parsed.get("candidate_name"),
        score=max(0, min(100, int(parsed.get("score", 0)))),
        matched_skills=list(parsed.get("matched_skills") or []),
        missing_skills=list(parsed.get("missing_skills") or []),
        reasoning=str(parsed.get("reasoning") or ""),
        usage={
            "prompt_tokens": llm_res.prompt_tokens,
            "completion_tokens": llm_res.completion_tokens,
            "total_tokens": llm_res.total_tokens,
        },
        estimated_cost_usd=estimate_cost_usd(llm_res.prompt_tokens, llm_res.completion_tokens),
    )
