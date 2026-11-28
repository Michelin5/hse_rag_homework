"""RAG implementation used by the assignment evaluators."""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from search import ReportSearch, to_context


SYSTEM_PROMPT = """Ты отвечаешь на вопросы по финансовой отчетности. Используй только предоставленные страницы отчетов.
Для чисел точно сохраняй знак, валюту, масштаб (тыс., млн, млрд), период и организацию. В таблице выбирай нужный столбец по заголовку, не по позиции числа в строке. Если вопрос состоит из нескольких частей, ответь на каждую.
Отвечай кратко и по существу. Не добавляй сведения, которых нет на страницах."""


class RAG:
    def __init__(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self.search = ReportSearch()
        self.session = requests.Session()
        self.top_k = int(os.getenv("RAG_TOP_K", "5"))

    def rag(self, question: str) -> dict:
        pages = self.search.search(question, k=self.top_k)
        context = to_context(pages)
        excerpts = "\n\n".join(
            f"Документ: {page['doc_id']}, организация: {page['organization']}, "
            f"страница PDF: {page['page']}\n{page['text']}"
            for page in pages
        )
        api_key = os.getenv("RAG_LLM_API_KEY") or os.environ["LLM_API_KEY"]
        response = self.session.post(
            "https://claude.gigaparsers.ru/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            json={
                "model": "deepseek-flash",
                "max_tokens": 1024,
                "temperature": 0,
                "thinking": {"type": "disabled"},
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": f"Вопрос: {question}\n\nСтраницы отчетов:\n{excerpts}"}],
            },
            timeout=120,
        )
        response.raise_for_status()
        answer = "".join(
            block["text"] for block in response.json()["content"] if block["type"] == "text"
        ).strip()
        return {"answer": answer, "context": context}
