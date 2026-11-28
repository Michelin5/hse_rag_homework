import json
from pathlib import Path
from statistics import mean

from eval.eval_functions import score_context
from search import ReportSearch, to_context


ROOT = Path(__file__).resolve().parent


def main() -> None:
    questions = [json.loads(line) for line in (ROOT / "data/train.jsonl").read_text(encoding="utf-8").splitlines()]
    search = ReportSearch()
    scores = {k: [] for k in (1, 2, 3, 4, 5, 6, 8)}
    for number, item in enumerate(questions, start=1):
        pages = search.search(item["question"], k=8)
        for k, rows in scores.items():
            rows.append(score_context(item["gold_context"], to_context(pages[:k])))
        if number % 25 == 0:
            print(f"Evaluated {number}/{len(questions)} questions", flush=True)
    for k, rows in scores.items():
        recall = mean(row["context_recall"] for row in rows)
        precision = mean(row["context_precision"] for row in rows)
        print(f"k={k}: context_recall={recall:.4f}, context_precision={precision:.4f}")


if __name__ == "__main__":
    main()
