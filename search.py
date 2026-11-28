import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from fastembed import TextEmbedding
from scipy import sparse

from build_index import MODEL_NAME


ROOT = Path(__file__).resolve().parent
ORGANIZATIONS = {
    "alfa": ("альфа-банк", "альфа банк"),
    "domrf": ("дом.рф", "дом рф", "домрф"),
    "gpb": ("газпромбанк-фонд", "газпромбанк - фонд", "газпромбанк фонд", "нпф газпромбанк"),
    "mkb": ("мкб", "московский кредитный банк"),
    "rshb": ("россельхозбанк", "рсхб"),
    "sber": ("сбербанк", "сбер"),
    "sovkom": ("совкомбанк",),
    "tbank": ("т-банк", "т банк", "тбанк", "тинькофф"),
    "vtb": ("втб",),
}
QUESTION_WORDS = {
    "ао", "пао", "зао", "банк", "банка", "банком", "группа", "группы", "группе",
    "как", "какова", "каково", "каков", "каковы", "какая", "какие", "какой",
    "сколько", "чему", "равен", "равна", "составил", "составила", "составили",
    "общий", "общая", "общие", "объем", "размер", "сумма",
    "составлял", "составляла", "составляли", "согласно", "данным", "данные",
    "отчет", "отчета", "отчете", "отчетности", "финансовой", "консолидированной",
    "консолидированно", "обобщенной", "годовой", "промежуточной", "мсфо",
    "за", "по", "на", "в", "из", "от", "до", "для", "к", "с", "и", "или",
    "год", "года", "году", "годы", "лет", "месяцев", "месяца", "месяцы",
    "шесть", "шести", "закончившихся", "состоянию", "итогам", "период",
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля",
    "августа", "сентября", "октября", "ноября", "декабря",
}


def mentioned_organizations(question: str) -> set[str]:
    normalized = question.lower().replace("ё", "е")
    return {
        prefix
        for prefix, aliases in ORGANIZATIONS.items()
        if any(alias in normalized for alias in aliases)
    }


def focus_query(question: str) -> str:
    normalized = question.lower().replace("ё", "е")
    normalized = re.sub(r"\b\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+20\d{2}\b", " ", normalized)
    normalized = re.sub(
        r"\b(?:общий объем|общая сумма|совокупный|совокупная|совокупные|итоговый|итоговая|итоговые)\b",
        " итого ",
        normalized,
    )
    for alias in sorted((alias for aliases in ORGANIZATIONS.values() for alias in aliases), key=len, reverse=True):
        normalized = normalized.replace(alias, " ")
    words = re.findall(r"[a-zа-я0-9]+", normalized)
    focused = [word for word in words if word not in QUESTION_WORDS and not re.fullmatch(r"20\d{2}", word)]
    return " ".join(focused) if len(focused) >= 2 else question


def to_context(results: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for result in results:
        grouped[result["doc_id"]].append(result["page"])
    return [{"doc_id": doc_id, "pages": sorted(set(pages))} for doc_id, pages in grouped.items()]


class ReportSearch:
    def __init__(self, index_dir: Path = ROOT / "index"):
        self.pages = [json.loads(line) for line in (index_dir / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
        self.chunks = [json.loads(line) for line in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.page_keys = [(item["doc_id"], item["page"]) for item in self.pages]
        self.page_orgs = np.asarray([key[0].split("_", 1)[0] for key in self.page_keys])
        self.page_lookup = {key: number for number, key in enumerate(self.page_keys)}
        self.chunk_page = np.asarray(
            [self.page_lookup[(item["doc_id"], item["page"])] for item in self.chunks], dtype=np.int32
        )
        self.vectors = np.load(index_dir / "vectors.npy", mmap_mode="r")
        self.lexical = sparse.load_npz(index_dir / "lexical.npz")
        self.vectorizer = joblib.load(index_dir / "vectorizer.joblib")
        self.model = TextEmbedding(model_name=MODEL_NAME, cache_dir=str(index_dir / "model_cache"), local_files_only=True)
        if len(self.chunks) != len(self.vectors) or len(self.chunks) != self.lexical.shape[0]:
            raise ValueError("Search index files disagree on the number of pages or chunks")

    def search(self, question: str, k: int = 5) -> list[dict]:
        search_query = focus_query(question)
        query_vector = np.asarray(next(self.model.query_embed(search_query)), dtype=np.float32)
        query_vector /= max(float(np.linalg.norm(query_vector)), 1e-12)
        dense_scores = self.vectors @ query_vector
        dense_by_page = np.full(len(self.pages), -1.0, dtype=np.float32)
        np.maximum.at(dense_by_page, self.chunk_page, dense_scores)

        lexical_query = self.vectorizer.transform([search_query])
        lexical_chunk_scores = (self.lexical @ lexical_query.T).toarray().ravel()
        lexical_scores = np.zeros(len(self.pages), dtype=np.float32)
        np.maximum.at(lexical_scores, self.chunk_page, lexical_chunk_scores)
        allowed_orgs = mentioned_organizations(question)
        candidates = np.flatnonzero(np.isin(self.page_orgs, list(allowed_orgs))) if allowed_orgs else np.arange(len(self.pages))
        dense_rank = candidates[np.argsort(dense_by_page[candidates])[-100:][::-1]]
        lexical_rank = candidates[np.argsort(lexical_scores[candidates])[-100:][::-1]]
        year_mentions = set(re.findall(r"20\d{2}", question))
        mentions_six_months = bool(re.search(r"шест[ьи] мес|6 мес|30 июня|полугод", question.lower()))
        scores = defaultdict(float)
        for rank, page_number in enumerate(dense_rank):
            scores[page_number] += 1.0 / (60 + rank + 1)
        for rank, page_number in enumerate(lexical_rank):
            scores[int(page_number)] += 8.0 / (60 + rank + 1)

        def adjusted_score(page_number: int) -> float:
            doc_id = self.pages[page_number]["doc_id"]
            score = scores[page_number]
            if year_mentions and any(f"_{year}_" in doc_id for year in year_mentions):
                score *= 4.0
            if mentions_six_months and doc_id.endswith("_6m"):
                score *= 1.5
            return score

        best_pages = sorted(scores, key=adjusted_score, reverse=True)
        return [self.pages[i] | {"score": adjusted_score(i)} for i in best_pages][:k]
