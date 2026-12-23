import io
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
TASK_1_DIR = BASE_DIR.parent / "task_1_analyzer_api"
for p in (str(BASE_DIR), str(TASK_1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import app_resilient
import llm_client


def main() -> None:
    client = TestClient(app_resilient.app)

    r1 = client.post("/analyze", data={"job_description": "Backend Python engineer with FastAPI."})
    assert r1.status_code == 400, f"Case 1 failed: {r1.status_code} {r1.text}"
    print("PASS Case 1 (400 missing input)")

    r2 = client.post(
        "/analyze",
        data={"job_description": "Backend Python engineer with FastAPI."},
        files={"resume_file": ("malware.exe", io.BytesIO(b"MZ..."), "application/octet-stream")},
    )
    assert r2.status_code == 415, f"Case 2 failed: {r2.status_code} {r2.text}"
    print("PASS Case 2 (415 unsupported file)")

    big_bytes = b"A" * (6 * 1024 * 1024)
    r3 = client.post(
        "/analyze",
        data={"job_description": "Backend Python engineer with FastAPI."},
        files={"resume_file": ("huge.txt", io.BytesIO(big_bytes), "text/plain")},
    )
    assert r3.status_code == 413, f"Case 3 failed: {r3.status_code} {r3.text}"
    print("PASS Case 3 (413 oversized file)")

    old_key = app_resilient.os.environ.get("GEMINI_API_KEY")
    app_resilient.os.environ["GEMINI_API_KEY"] = ""
    try:
        r4 = client.post(
            "/analyze",
            data={
                "job_description": "Backend Python engineer with FastAPI.",
                "resume_text": "Karthik Nair, Python developer.",
            },
        )
        assert r4.status_code == 502, f"Case 4 failed: {r4.status_code} {r4.text}"
        assert "X-Request-ID" in r4.headers
        assert "AIza" not in r4.text
        print("PASS Case 4 (502 masked missing key)")
    finally:
        if old_key is not None:
            app_resilient.os.environ["GEMINI_API_KEY"] = old_key

    calls = {"count": 0}
    orig_urlopen = llm_client.urllib.request.urlopen

    class FakeResp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def flaky_urlopen(req, timeout=25.0):
        calls["count"] += 1
        if calls["count"] == 1:
            raise llm_client.urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", hdrs=None, fp=None
            )
        return FakeResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "candidate_name": "Karthik Nair",
                                            "score": 80,
                                            "matched_skills": ["Python", "FastAPI"],
                                            "missing_skills": ["Docker"],
                                            "reasoning": "Recovered after retry.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 40,
                    "totalTokenCount": 90,
                },
            }
        )

    llm_client.urllib.request.urlopen = flaky_urlopen
    try:
        res = llm_client.call_gemini_json(
            "Return JSON", api_key="test-key", base_delay_sec=0.01
        )
        assert res.attempts == 2 and res.data["score"] == 80, f"Unexpected retry result: {res}"

        r5 = client.get("/health")
        assert r5.status_code == 200
        assert "X-Request-ID" in r5.headers and "X-Latency-Ms" in r5.headers
        print("PASS Case 5 (retry + headers)")
    finally:
        llm_client.urllib.request.urlopen = orig_urlopen


if __name__ == "__main__":
    main()
