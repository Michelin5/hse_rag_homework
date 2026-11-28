import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from fastembed import TextEmbedding
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from text_processing import stem_tokens


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def split_page(text: str, max_chars: int = 600, overlap: int = 100):
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            line_break = text.rfind("\n", start + max_chars // 2, end)
            if line_break > 0:
                end = line_break + 1
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def build_index(pages_path: Path, output_dir: Path, cache_dir: Path, lexical_only: bool = False) -> None:
    pages = [json.loads(line) for line in pages_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = []
    for page in pages:
        for chunk_number, text in enumerate(split_page(page["text"])):
            chunks.append({
                "doc_id": page["doc_id"],
                "page": page["page"],
                "chunk": chunk_number,
                "text": text,
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "chunks.jsonl").open("w", encoding="utf-8") as output:
        for chunk in chunks:
            output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Prepared {len(chunks)} chunks from {len(pages)} pages", flush=True)

    if not lexical_only:
        model = TextEmbedding(model_name=MODEL_NAME, cache_dir=str(cache_dir))
        vector_rows = []
        for count, vector in enumerate(model.embed((item["text"] for item in chunks), batch_size=32), start=1):
            vector_rows.append(vector)
            if count % 2_000 == 0:
                print(f"Embedded {count}/{len(chunks)} chunks", flush=True)
        vectors = np.asarray(vector_rows, dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        np.save(output_dir / "vectors.npy", vectors)
        print(f"Saved dense vectors: {vectors.shape}", flush=True)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        tokenizer=stem_tokens,
        token_pattern=None,
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    lexical = vectorizer.fit_transform(chunk["text"] for chunk in chunks)
    sparse.save_npz(output_dir / "lexical.npz", lexical)
    joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
    print(f"Saved lexical index: {lexical.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, default=ROOT / "index/pages.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "index")
    parser.add_argument("--lexical-only", action="store_true", help="Rebuild lexical index, keeping existing dense vectors")
    args = parser.parse_args()
    build_index(args.pages, args.output_dir, args.output_dir / "model_cache", args.lexical_only)


if __name__ == "__main__":
    main()
