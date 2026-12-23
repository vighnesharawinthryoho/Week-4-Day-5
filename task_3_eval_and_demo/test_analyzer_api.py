import io
import sys
from pathlib import Path
from types import SimpleNamespace
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
TASK2_DIR = ROOT / "task_2_resilience_and_batch"
if str(TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(TASK2_DIR))

import app_resilient  

client = TestClient(app_resilient.app)


def _mock_llm_result(data: dict, prompt_tokens: int = 120, completion_tokens: int = 60):
    return SimpleNamespace(
        data=data,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def test_analyze_success_mocked(monkeypatch):
    payload = {
        "candidate_name": "Ananya Rao",
        "score": 88,
        "matched_skills": ["Python", "FastAPI", "SQL"],
        "missing_skills": ["Docker"],
        "reasoning": "Strong backend and API fundamentals; Docker not listed.",
    }

    monkeypatch.setattr(
        app_resilient,
        "call_gemini_json",
        lambda prompt: _mock_llm_result(payload, prompt_tokens=120, completion_tokens=60),
    )

    resp = client.post(
        "/analyze",
        data={
            "job_description": "Need Python, FastAPI, SQL, and Docker",
            "resume_text": "Python FastAPI SQL backend engineer",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["candidate_name"] == "Ananya Rao"
    assert body["score"] == 88
    assert body["usage"]["total_tokens"] == 180


def test_analyze_invalid_json_then_success(monkeypatch):
    state = {"calls": 0}

    def fake_call_gemini_json(prompt: str):
        state["calls"] += 1
        if state["calls"] == 1:
            raise app_resilient.LLMClientError(
                code="INVALID_JSON",
                message="Upstream model returned invalid JSON; retried before surfacing error.",
                status_code=502,
            )
        return _mock_llm_result(
            {
                "candidate_name": "Karthik Nair",
                "score": 81,
                "matched_skills": ["Python", "SQL"],
                "missing_skills": [],
                "reasoning": "Recovered on retry.",
            },
            prompt_tokens=140,
            completion_tokens=70,
        )

    monkeypatch.setattr(app_resilient, "call_gemini_json", fake_call_gemini_json)

    first = client.post(
        "/analyze",
        data={
            "job_description": "Python and SQL backend role",
            "resume_text": "Python and SQL experience",
        },
    )
    assert first.status_code in (502, 503)
    assert "X-Request-ID" in first.headers

    second = client.post(
        "/analyze",
        data={
            "job_description": "Python and SQL backend role",
            "resume_text": "Python and SQL experience",
        },
    )
    assert second.status_code == 200
    assert second.json()["score"] == 81
    assert state["calls"] == 2


def test_analyze_empty_file():
    resp = client.post(
        "/analyze",
        data={"job_description": "Python backend engineer"},
        files={"resume_file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert resp.status_code in (400, 415, 422)


def test_analyze_wrong_file_type():
    resp = client.post(
        "/analyze",
        data={"job_description": "Python backend engineer"},
        files={"resume_file": ("resume.exe", io.BytesIO(b"MZ\x90\x00binary"), "application/octet-stream")},
    )
    assert resp.status_code in (400, 415, 422)
