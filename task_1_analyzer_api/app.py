import json
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from extractors import read_upload_text
from schemas import AnalyzeResponse

BASE_DIR = Path(__file__).resolve().parent
for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

app = FastAPI(title="AI Resume Analyzer API", version="1.0.0")


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    input_rate = float(os.getenv("INPUT_COST_PER_1M", "0.10"))
    output_rate = float(os.getenv("OUTPUT_COST_PER_1M", "0.40"))
    cost = (prompt_tokens / 1_000_000) * input_rate + (completion_tokens / 1_000_000) * output_rate
    return round(cost, 6)


def _run_analysis(request_id: str, resume_text: str, job_description: str) -> tuple[dict, dict[str, int]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=502, detail="GEMINI_API_KEY is missing.")

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").removeprefix("models/")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )

    prompt = (
        "Analyze the resume against the job description. "
        "Return ONLY valid JSON with these exact keys: "
        "candidate_name (string or null), score (integer 0-100), "
        "matched_skills (list of strings), missing_skills (list of strings), reasoning (string).\n\n"
        f"Job Description:\n{job_description}\n\n"
        f"Resume:\n{resume_text}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"[{request_id}] Gemini HTTP {exc.code}: {err_text[:300]}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"[{request_id}] Gemini request failed: {exc}",
        ) from exc

    try:
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"[{request_id}] Invalid JSON returned by Gemini.",
        ) from exc

    meta = body.get("usageMetadata", {})
    usage = {
        "prompt_tokens": int(meta.get("promptTokenCount", 0)),
        "completion_tokens": int(meta.get("candidatesTokenCount", 0)),
        "total_tokens": int(meta.get("totalTokenCount", 0)),
    }

    normalized = {
        "candidate_name": parsed.get("candidate_name"),
        "score": max(0, min(100, int(parsed.get("score", 0)))),
        "matched_skills": list(parsed.get("matched_skills") or []),
        "missing_skills": list(parsed.get("missing_skills") or []),
        "reasoning": str(parsed.get("reasoning") or ""),
    }
    return normalized, usage


@app.get("/health")
def health() -> dict[str, str]:
    api_key_loaded = bool(os.getenv("GEMINI_API_KEY"))
    return {"status": "ok", "api_key_configured": str(api_key_loaded).lower()}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
    job_description: str = Form(..., min_length=10),
    resume_text: str | None = Form(default=None),
    resume_file: UploadFile | None = File(default=None),
) -> AnalyzeResponse:
    request_id = str(uuid.uuid4())

    if resume_file is not None and (resume_file.filename or "").strip():
        text = await read_upload_text(resume_file)
    elif resume_text and resume_text.strip():
        text = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide resume_file or resume_text.")

    result, usage = _run_analysis(request_id, text, job_description)
    return AnalyzeResponse(
        request_id=request_id,
        candidate_name=result["candidate_name"],
        score=result["score"],
        matched_skills=result["matched_skills"],
        missing_skills=result["missing_skills"],
        reasoning=result["reasoning"],
        usage=usage,
        estimated_cost_usd=estimate_cost_usd(usage["prompt_tokens"], usage["completion_tokens"]),
    )
