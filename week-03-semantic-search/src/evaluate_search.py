import csv
from pathlib import Path
from src.search_engine import SemanticSearchEngine

engine = SemanticSearchEngine()

test_cases = [
    ("I want to learn Python coding", "Python Programming for Beginners"),
    ("How can machines learn from data and make predictions?", "Machine Learning Hands-on Workshop"),
    ("How do computers understand human language?", "Natural Language Processing Workshop"),
    ("How can I bake a chocolate cake?", "No relevant result")
]

rows = []

for query, expected in test_cases:
    results = engine.search(query, top_k=3, threshold=0.20)
    displayed = [r for r in results if r["should_display"]]

    actual = displayed[0]["title"] if displayed else "No result displayed"
    score = results[0]["score"] if results else 0

    rows.append({
        "query": query,
        "expected_result": expected,
        "actual_top_result": actual,
        "top_score": score,
        "expected_match": (actual == expected or (expected == "No relevant result" and actual == "No result displayed")),
        "displayed_results_count": len(displayed)
    })

output_path = Path("evaluation.csv")

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Evaluation completed!")
print("CSV saved at:", output_path.resolve())

for row in rows:
    print(row)
