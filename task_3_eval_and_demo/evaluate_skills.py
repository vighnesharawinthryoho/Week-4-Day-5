import json
from pathlib import Path

ALIASES = {
    "postgres": "postgresql",
    "postgre": "postgresql",
    "k8s": "kubernetes",
    "node.js": "nodejs",
    "tailwind css": "tailwindcss",
    "next.js": "nextjs",
    "etl pipelines": "etl",
    "sklearn": "scikit-learn",
}


def normalize_skill(skill: str) -> str:
    s = skill.lower().strip()
    return ALIASES.get(s, s)


def evaluate_set(records: list[dict], field: str) -> dict:
    tp = fp = fn = exact = 0
    for rec in records:
        gold = {normalize_skill(s) for s in rec["expected_skills"]}
        pred = {normalize_skill(s) for s in rec[field]}
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        if gold == pred:
            exact += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = exact / len(records) if records else 0.0
    return {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "exact_match_accuracy": round(accuracy, 2),
    }


def avg_score_diff(records: list[dict]) -> float:
    diffs = [abs(r["run1_score"] - r["run2_score"]) for r in records]
    return round(sum(diffs) / len(diffs), 2) if diffs else 0.0


def main() -> None:
    path = Path(__file__).resolve().parent / "golden_resumes.json"
    records = json.loads(path.read_text(encoding="utf-8"))

    base = evaluate_set(records, "baseline_pred")
    improved = evaluate_set(records, "improved_pred")
    delta = avg_score_diff(records)

    print(f"Baseline: precision={base['precision']}, recall={base['recall']}, accuracy={base['exact_match_accuracy']}")
    print(f"Improved: precision={improved['precision']}, recall={improved['recall']}, accuracy={improved['exact_match_accuracy']}")
    print(f"Avg score diff (2 runs): {delta}")


if __name__ == "__main__":
    main()
