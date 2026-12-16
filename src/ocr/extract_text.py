"""Compatibility wrapper around page-aware PyMuPDF/Tesseract extraction."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import fitz

try:
    from .pdf_extractor import extract_page, extract_pdf_pages
except ImportError:  # Supports the repository's direct-script execution style.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ocr.pdf_extractor import extract_page, extract_pdf_pages


class NCERTOCRProcessor:
    """Extract native PDF text and OCR scanned pages with Tesseract as needed."""

    def process_pdf_textbook(self, pdf_path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        language, pages = extract_pdf_pages(
            pdf_path,
            subject=metadata.get("subject"),
            declared_language=metadata.get("language"),
        )
        result_metadata = {**metadata, "language": language}
        result_metadata.setdefault("source_file", Path(pdf_path).name)
        return {"metadata": result_metadata, "pages": pages}

    def extract_text_from_image(self, image_path: str, language: str = "English") -> dict[str, Any]:
        """OCR a standalone page image through the same configured engine."""
        with fitz.open(image_path) as document:
            if not document:
                raise RuntimeError(f"Could not read page image: {image_path}")
            page_result = extract_page(
                document[0], 1, language=language, force_ocr=True
            )
        return {
            "full_text": page_result["text"],
            "confidence": None,
            "extraction_method": page_result["extraction_method"],
        }

    def process_textbook(self, textbook_folder: str, metadata: dict[str, Any]) -> dict[str, Any]:
        """Process sorted PNG pages using the same OCR languages/settings."""
        image_files = sorted(Path(textbook_folder).glob("*.png"))
        pages = []
        for page_number, image_path in enumerate(image_files, 1):
            extracted = self.extract_text_from_image(
                str(image_path), language=metadata.get("language", "English")
            )
            pages.append({
                "page_number": page_number,
                "text": extracted["full_text"],
                "extraction_method": extracted["extraction_method"],
                "review_required": not bool(extracted["full_text"].strip()),
            })
        return {"metadata": metadata, "pages": pages}


def main() -> None:
    """Small local entry point for OCRing a page-image directory."""
    processor = NCERTOCRProcessor()
    source = Path("data/processed/images/grade_8_math_hi")
    metadata = {
        "grade": 8,
        "subject": "Mathematics",
        "language": "Hindi",
        "title": "Mathematics - Class 8",
    }
    if not source.exists():
        raise FileNotFoundError(f"Image directory not found: {source}")
    result = processor.process_textbook(str(source), metadata)
    output_dir = Path("data/processed/ocr_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "grade_8_Mathematics_Hindi.json"
    output_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved page text to {output_file}")


if __name__ == "__main__":
    main()
