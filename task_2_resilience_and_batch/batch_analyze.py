import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from llm_client import LLMClientError, call_gemini_json


def load_items(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig").strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]



def main() -> None:
    parser = argparse.ArgumentParser(description="Resilient batch resume analyzer.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--env", type=Path, default=BASE_DIR.parent / "task_1_analyzer_api" / ".env")
    args = parser.parse_args()

    if args.env.exists():
       load_dotenv(args.env, override=True)

    in_rate = float(os.getenv("INPUT_COST_PER_1M", "0.10"))
    out_rate = float(os.getenv("OUTPUT_COST_PER_1M", "0.40"))

    items = load_items(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    fail_count = 0
    total_cost = 0.0

    with args.output.open("w", encoding="utf-8") as out:
        for idx, item in enumerate(items, start=1):
            item_id = item.get("id", f"item_{idx}")
            jd = (item.get("job_description") or "").strip()
            resume = (item.get("resume_text") or "").strip()

            if not jd or not resume:
                out.write(json.dumps({"id": item_id, "status": "failed", "error": "MISSING_INPUT"}) + "\n")
                fail_count += 1
                continue

            prompt = (
                "Return ONLY valid JSON with keys: candidate_name, score (0-100 int), "
                "matched_skills (list[str]), missing_skills (list[str]), reasoning (str).\n"
                f"Job Description:\n{jd}\n\nResume:\n{resume}"
            )
            try:
                res = call_gemini_json(prompt)
                cost = round(
                    (res.prompt_tokens / 1_000_000) * in_rate
                    + (res.completion_tokens / 1_000_000) * out_rate,
                    6,
                )
                total_cost += cost
                out.write(json.dumps({
                    "id": item_id,
                    "status": "ok",
                    "attempts": res.attempts,
                    "result": res.data,
                    "total_tokens": res.total_tokens,
                    "estimated_cost_usd": cost,
                }) + "\n")
                ok_count += 1
            except LLMClientError as exc:
                out.write(json.dumps({
                    "id": item_id,
                    "status": "failed",
                    "error": exc.code,
                    "message": exc.message,
                }) + "\n")
                fail_count += 1

    print(f"Batch complete: {ok_count} succeeded, {fail_count} failed, total_cost_usd={round(total_cost, 6)}")


if __name__ == "__main__":
    main()
