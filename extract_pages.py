import argparse
import json
from pathlib import Path

import pdfplumber


ROOT = Path(__file__).resolve().parent


def extract_pages(manifest_path: Path, reports_dir: Path, output_path: Path, doc_ids: set[str] | None = None) -> None:
    documents = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if doc_ids is not None:
        documents = [doc for doc in documents if doc["doc_id"] in doc_ids]
        missing = doc_ids - {doc["doc_id"] for doc in documents}
        if missing:
            raise ValueError(f"Unknown doc_id: {', '.join(sorted(missing))}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    page_count = 0
    empty_pages = []
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            for doc in documents:
                pdf_path = reports_dir / doc["path"]
                if not pdf_path.is_file():
                    raise FileNotFoundError(f"Missing report: {pdf_path}")
                with pdfplumber.open(pdf_path) as pdf:
                    if len(pdf.pages) != doc["pages"]:
                        raise ValueError(
                            f"Page count mismatch for {doc['doc_id']}: "
                            f"manifest={doc['pages']}, PDF={len(pdf.pages)}"
                        )
                    for page_number, page in enumerate(pdf.pages, start=1):
                        text = (page.extract_text(x_tolerance=2, y_tolerance=3) or "").strip()
                        if not text:
                            empty_pages.append((doc["doc_id"], page_number))
                        record = {
                            "doc_id": doc["doc_id"],
                            "organization": doc["organization"],
                            "page": page_number,
                            "text": text,
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        page_count += 1
                print(f"{doc['doc_id']}: {doc['pages']} pages", flush=True)
        temporary_path.replace(output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Saved {page_count} pages to {output_path}")
    print(f"Pages without extractable text: {len(empty_pages)}")
    if empty_pages:
        print("First empty pages:", empty_pages[:20])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/documents.jsonl")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "data/reports")
    parser.add_argument("--output", type=Path, default=ROOT / "index/pages.jsonl")
    parser.add_argument("--doc-id", action="append", help="Extract only these document IDs; repeat as needed")
    args = parser.parse_args()
    extract_pages(args.manifest, args.reports_dir, args.output, set(args.doc_id) if args.doc_id else None)


if __name__ == "__main__":
    main()
