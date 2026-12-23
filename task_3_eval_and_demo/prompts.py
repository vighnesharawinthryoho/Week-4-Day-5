BASELINE_PROMPT = """
Extract candidate skills from the resume and score fit against the job description.
Return JSON with keys: candidate_name, score, skills, reasoning.
""".strip()

IMPROVED_PROMPT = """
You are a deterministic resume skill extractor and evaluator.
Rules:
1. Normalize skill aliases to canonical lowercase names (e.g., "postgres" -> "postgresql", "k8s" -> "kubernetes", "node.js" -> "nodejs", "etl pipelines" -> "etl").
2. Extract skills mentioned directly OR clearly evidenced in project/experience bullets.
3. Do not invent skills not supported by the resume text.
4. Score 0-100 using an objective rubric (skill overlap 60%, depth/recency 25%, clarity 15%).
5. Return strictly valid JSON matching the schema:
   {"candidate_name": str, "score": int, "skills": [str], "reasoning": str}
""".strip()
