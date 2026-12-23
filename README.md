# AI Resume Analyzer API

## Purpose
A FastAPI service that evaluates candidate resumes against a job description and returns structured JSON (fit score, matched/missing skills, reasoning, token/cost estimates, and request IDs), backed by retry/timeout resilience, batch processing, and mocked evaluation tests.

## Architecture
- `task_1_analyzer_api/`: Core FastAPI app (`app.py`), text/file extractors (`extractors.py`), Pydantic schemas (`schemas.py`), and local `.env` (gitignored).
- `task_2_resilience_and_batch/`: Resilience middleware (`middleware.py`), retry/timeout client (`llm_client.py`), guarded API (`app_resilient.py`), CLI batch runner (`batch_analyze.py`), and failure-case checks (`test_failure_cases.py`).
- `task_3_eval_and_demo/`: Mocked `TestClient` suite (`test_analyzer_api.py`), 8-resume golden set (`golden_resumes.json`), prompt variants (`prompts.py`), and evaluation script (`evaluate_skills.py`).

## Setup
1. Install dependencies:
   ```powershell
   python -m pip install fastapi uvicorn python-dotenv pydantic pytest coverage httpx
