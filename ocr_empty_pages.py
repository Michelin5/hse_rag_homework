import argparse
import io
import json
import subprocess
from pathlib import Path

import pypdfium2


ROOT = Path(__file__).resolve().parent


def recognize_page(pdf: pypdfium2.PdfDocument, page_number: int, tessdata_dir: Path | None) -> str:
    page = pdf[page_number - 1]
    image = page.render(scale=2).to_pil()
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    command = ["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3"]
    if tessdata_dir is not None:
        command += ["--tessdata-dir", str(tessdata_dir)]
    result = subprocess.run(command, input=image_bytes.getvalue(), capture_output=True, check=True)
    return result.stdout.decode("utf-8").strip()


def ocr_empty_pages(
    pages_path: Path,
    manifest_path: Path,
    reports_dir: Path,
    tessdata_dir: Path | None,
    minimum_chars: int,
) -> None:
    documents = {
        doc["doc_id"]: doc
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if (doc := json.loads(line.strip()))
    }
    temporary_path = pages_path.with_suffix(pages_path.suffix + ".tmp")
    current_doc_id = None
    pdf = None
    ocr_count = 0
    still_empty = []
    try:
        with pages_path.open(encoding="utf-8") as source, temporary_path.open("w", encoding="utf-8") as output:
            for line in source:
                row = json.loads(line)
                if len(row["text"]) < minimum_chars:
                    doc_id = row["doc_id"]
                    if doc_id != current_doc_id:
                        if pdf is not None:
                            pdf.close()
                        pdf = pypdfium2.PdfDocument(reports_dir / documents[doc_id]["path"])
                        current_doc_id = doc_id
                    row["text"] = recognize_page(pdf, row["page"], tessdata_dir)
                    row["extraction_method"] = "ocr"
                    ocr_count += 1
                    if not row["text"]:
                        still_empty.append((doc_id, row["page"]))
                    if ocr_count % 25 == 0:
                        print(f"OCR: {ocr_count} pages", flush=True)
                else:
                    row.setdefault("extraction_method", "pdf_text")
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary_path.replace(pages_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        if pdf is not None:
            pdf.close()
    print(f"OCR completed: {ocr_count} pages; still empty: {len(still_empty)}")
    if still_empty:
        print("First empty pages:", still_empty[:20])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, default=ROOT / "index/pages.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/documents.jsonl")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "data/reports")
    parser.add_argument("--tessdata-dir", type=Path)
    parser.add_argument("--minimum-chars", type=int, default=20)
    args = parser.parse_args()
    ocr_empty_pages(args.pages, args.manifest, args.reports_dir, args.tessdata_dir, args.minimum_chars)


if __name__ == "__main__":
    main()
