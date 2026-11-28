"""Из корня репозитория: python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx"""

import argparse
import json
from collections import deque
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter, sleep

from openpyxl import Workbook, load_workbook
from requests import HTTPError

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG


class RateLimiter:
    def __init__(self):
        self.calls = deque()

    def wait(self):
        while True:
            now = monotonic()
            while self.calls and now - self.calls[0] >= 61:
                self.calls.popleft()
            if len(self.calls) < 10:
                self.calls.append(now)
                return
            sleep(max(0.1, 61 - (now - self.calls[0])))


def retry_rate_limit(call, limiter):
    for attempt in range(4):
        try:
            return call()
        except HTTPError as error:
            if error.response is None or error.response.status_code != 429 or attempt == 3:
                raise
            print("Лимит API: ожидание 61 с перед повтором", flush=True)
            sleep(61)
            limiter.wait()


def read_items(dataset_path):
    if dataset_path.suffix.lower() == ".jsonl":
        with dataset_path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)
        return

    source = load_workbook(dataset_path, read_only=True, data_only=True)
    try:
        rows = source.worksheets[0].values
        headers = next(rows, ())
        required = {"question_id", "question", "gold_context", "gold_answer"}
        if not required.issubset(headers):
            raise ValueError(f"В первом листе не хватает колонок: {required.difference(headers)}")
        for values in rows:
            if all(value is None for value in values):
                continue
            item = dict(zip(headers, values))
            item["gold_context"] = json.loads(item["gold_context"])
            yield item
    finally:
        source.close()


def evaluate(dataset_path, output_path=None):
    dataset_path = Path(dataset_path)
    if output_path is None:
        output_path = dataset_path.with_name(dataset_path.stem + "_results.xlsx")
    output_path = Path(output_path)
    if output_path.resolve() == dataset_path.resolve():
        raise ValueError("Выберите для отчёта отдельный файл.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_path.with_suffix(".progress.jsonl")
    items = list(read_items(dataset_path))
    if not items:
        raise ValueError("В датасете нет вопросов.")

    system = RAG()
    results = []
    if progress_path.exists():
        with progress_path.open(encoding="utf-8") as progress:
            results = [json.loads(line) for line in progress if line.strip()]
        if len(results) > len(items) or any(
            saved["question_id"] != item["question_id"]
            or saved["question"] != item["question"]
            or saved["gold_answer"] != item["gold_answer"]
            or saved["gold_context"] != json.dumps(item["gold_context"], ensure_ascii=False)
            for saved, item in zip(results, items)
        ):
            raise ValueError(f"Файл прогресса {progress_path} не соответствует датасету.")
        print(f"Восстановлено {len(results)}/{len(items)} вопросов", flush=True)

    limiter = RateLimiter()
    for item in items[len(results):]:
        limiter.wait()
        start = perf_counter()
        prediction = retry_rate_limit(lambda: system.rag(item["question"]), limiter)
        elapsed = perf_counter() - start
        context_scores = score_context(item["gold_context"], prediction["context"])
        limiter.wait()
        answer_score = retry_rate_limit(lambda: score_answer(item["gold_answer"], prediction["answer"]), limiter)
        row = {
            "question_id": item["question_id"],
            "question": item["question"],
            "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
            "gold_answer": item["gold_answer"],
            "context": json.dumps(prediction["context"], ensure_ascii=False),
            "answer": prediction["answer"],
            **context_scores,
            "answer_correctness": answer_score["answer_correctness"],
            "time": elapsed,
        }
        with progress_path.open("a", encoding="utf-8") as progress:
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
        results.append(row)
        if len(results) % 10 == 0 or len(results) == len(items):
            print(f"Оценено {len(results)}/{len(items)} вопросов", flush=True)

    report = Workbook()
    summary = report.active
    summary.title = "Итоги"
    metrics = ("context_recall", "context_precision", "answer_correctness", "time")
    summary.append(metrics)
    summary.append([mean(row[key] for row in results) for key in metrics])
    details = report.create_sheet("По вопросам")
    columns = list(results[0])
    details.append(columns)
    for row in results:
        details.append([row[key] for key in columns])
        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # Сохранить как текст, даже если ответ начинается с "=".

    report.save(output_path)
    progress_path.unlink(missing_ok=True)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", type=Path, help="Путь для сохранения Excel-отчёта")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output))
