"""Page-aware PDF text extraction with Tesseract OCR fallback.

PyMuPDF extracts native text wherever available. Pages that look scanned or
have a poor text layer are OCRed through PyMuPDF's Tesseract integration.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import fitz


DEFAULT_MIN_NATIVE_CHARS = 40
DEFAULT_MIN_TEXT_ON_IMAGE_PAGE = 200
DEFAULT_IMAGE_COVERAGE_THRESHOLD = 0.55
DEFAULT_OCR_DPI = 300


def _configure_tesseract() -> None:
    """Find common Windows installs and expose their traineddata to PyMuPDF."""
    if shutil.which("tesseract"):
        return
    if sys.platform != "win32":
        return
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR",
    ]
    for install_dir in candidates:
        executable = install_dir / "tesseract.exe"
        tessdata = install_dir / "tessdata"
        if executable.is_file():
            os.environ["PATH"] = str(install_dir) + os.pathsep + os.environ.get("PATH", "")
            if tessdata.is_dir() and not os.environ.get("TESSDATA_PREFIX"):
                os.environ["TESSDATA_PREFIX"] = str(tessdata)
            return


def _script_language(text: str) -> str | None:
    """Infer the dominant text language instead of reacting to one quote.

    NCERT English books often contain a Hindi/Sanskrit verse or a few Devanagari
    examples. Treating any Devanagari character as proof that the whole PDF is
    Hindi mislabeled such books and corrupted language-filtered retrieval.
    """
    devanagari_chars = sum("\u0900" <= char <= "\u097f" for char in text)
    latin_chars = sum(char.isascii() and char.isalpha() for char in text)
    total = devanagari_chars + latin_chars
    if total < 20:
        return None
    if devanagari_chars / total >= 0.25:
        return "Hindi"
    if latin_chars / total >= 0.75:
        return "English"
    return "Hindi" if devanagari_chars > latin_chars else "English"


def detect_document_language(
    pdf_path: str | Path,
    subject: str | None = None,
    native_text: str = "",
    declared_language: str | None = None,
) -> str:
    """Return the dominant document language with explicit language metadata."""
    declared = (declared_language or "").strip().casefold()
    subject_value = (subject or "").strip().casefold()
    stem = Path(pdf_path).stem.casefold()
    combined = f"{stem} {subject_value} {declared}"

    # Caller-provided language is explicit; filename hints are only fallbacks
    # when there is too little text to identify the dominant script.
    explicit = {
        "english": "English", "en": "English",
        "hindi": "Hindi", "hin": "Hindi",
        "sanskrit": "Sanskrit", "san": "Sanskrit",
        "marathi": "Marathi", "mar": "Marathi",
    }.get(declared)
    if explicit:
        return explicit

    detected = _script_language(native_text)
    if detected:
        return detected

    if "sanskrit" in combined or re.search(r"(?:^|[_\W])san(?:$|[_\W])", combined):
        return "Sanskrit"
    if "marathi" in combined or re.search(r"(?:^|[_\W])mar(?:$|[_\W])", combined):
        return "Marathi"
    if "hindi" in combined or re.search(r"(?:^|[_\W])hin(?:$|[_\W])", combined):
        return "Hindi"
    if re.search(r"(?:^|[_\W])hi(?:$|[_\W])", stem):
        return "Hindi"
    return "English"


def tesseract_language(language: str) -> str:
    """Map document languages to installed Tesseract traineddata codes."""
    override = os.environ.get("OCR_TESSERACT_LANG", "").strip()
    if override:
        return override
    normalized = language.casefold()
    return {
        "english": "eng",
        "hindi": "hin+eng",
        "sanskrit": "san+hin+eng",
        "marathi": "mar+hin+eng",
    }.get(normalized, "eng")


def _image_coverage(page: fitz.Page) -> float:
    """Estimate the fraction of a page covered by raster images."""
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    rects = []
    seen = set()
    for image in page.get_images(full=True):
        xref = image[0]
        for rect in page.get_image_rects(xref):
            key = tuple(round(v, 1) for v in rect)
            if key not in seen:
                seen.add(key)
                rects.append(rect)
    # Overlapping images may be counted twice; cap the estimate at one.
    return min(sum(float(rect.width * rect.height) for rect in rects) / page_area, 1.0)


def _needs_ocr(
    native_text: str,
    image_coverage: float,
    min_native_chars: int,
    min_text_on_image_page: int,
    image_coverage_threshold: float,
) -> tuple[bool, str | None]:
    meaningful_chars = sum(character.isalnum() for character in native_text)
    replacement_chars = native_text.count("\ufffd")
    corrupt_layer = replacement_chars > 0
    if meaningful_chars < min_native_chars:
        # Empty/near-empty pages with no raster content are likely blank or
        # vector-only artwork; OCR cannot recover useful text from them.
        # Keep them in the audit report for review without invoking Tesseract.
        if image_coverage < 0.01:
            return False, "sparse_text_without_scanned_image"
        return True, "little_or_no_native_text"
    if corrupt_layer:
        return True, "replacement_characters_in_text_layer"
    if image_coverage >= image_coverage_threshold and meaningful_chars < min_text_on_image_page:
        return True, "large_image_with_sparse_text_layer"
    return False, None


def extract_page(
    page: fitz.Page,
    page_number: int,
    *,
    language: str = "English",
    force_ocr: bool = False,
    dpi: int = DEFAULT_OCR_DPI,
    min_native_chars: int = DEFAULT_MIN_NATIVE_CHARS,
    min_text_on_image_page: int = DEFAULT_MIN_TEXT_ON_IMAGE_PAGE,
    image_coverage_threshold: float = DEFAULT_IMAGE_COVERAGE_THRESHOLD,
) -> dict[str, Any]:
    """Extract one PDF page; OCR scanned, mixed, or suspicious text pages."""
    native_text = page.get_text("text", sort=True).strip()
    coverage = _image_coverage(page)
    should_ocr, reason = _needs_ocr(
        native_text,
        coverage,
        min_native_chars,
        min_text_on_image_page,
        image_coverage_threshold,
    )
    if force_ocr:
        should_ocr, reason = True, "forced_by_configuration"

    method = "native_text"
    text = native_text
    ocr_error = None
    if should_ocr:
        try:
            _configure_tesseract()
            text_page = page.get_textpage_ocr(
                language=tesseract_language(language),
                dpi=dpi,
                full=True,
            )
            text = page.get_text("text", textpage=text_page, sort=True).strip()
            method = "tesseract_ocr"
        except Exception as exc:
            ocr_error = str(exc)
            raise RuntimeError(
                f"OCR failed on PDF page {page_number} using language "
                f"'{tesseract_language(language)}'. Install Tesseract and the "
                "matching traineddata files, or set TESSDATA_PREFIX / "
                f"OCR_TESSERACT_LANG. Original error: {exc}"
            ) from exc

    meaningful_extracted_chars = sum(character.isalnum() for character in text)
    review_reasons = []
    if should_ocr and meaningful_extracted_chars < min_native_chars:
        review_reasons.append("ocr_returned_little_or_no_text")
    if reason == "sparse_text_without_scanned_image":
        review_reasons.append(reason)
    if not text:
        review_reasons.append("page_has_no_extractable_text")

    return {
        "page_number": page_number,
        "text": text,
        "extraction_method": method,
        "native_char_count": len(native_text),
        "extracted_char_count": len(text),
        "image_coverage": round(coverage, 3),
        "ocr_reason": reason,
        "ocr_error": ocr_error,
        "review_required": bool(review_reasons),
        "review_reasons": review_reasons,
    }


def extract_pdf_pages(
    pdf_path: str | Path,
    *,
    subject: str | None = None,
    declared_language: str | None = None,
    force_ocr: bool | None = None,
    dpi: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract all pages in order and return inferred language plus page data."""
    path = Path(pdf_path)
    force_ocr = (
        os.environ.get("OCR_FORCE", "false").strip().casefold() in {"1", "true", "yes"}
        if force_ocr is None else force_ocr
    )
    dpi = dpi or int(os.environ.get("OCR_DPI", str(DEFAULT_OCR_DPI)))
    min_native_chars = int(os.environ.get("OCR_MIN_NATIVE_CHARS", str(DEFAULT_MIN_NATIVE_CHARS)))
    min_text_on_image_page = int(os.environ.get(
        "OCR_MIN_TEXT_ON_IMAGE_PAGE", str(DEFAULT_MIN_TEXT_ON_IMAGE_PAGE)
    ))
    image_coverage_threshold = float(os.environ.get(
        "OCR_IMAGE_COVERAGE_THRESHOLD", str(DEFAULT_IMAGE_COVERAGE_THRESHOLD)
    ))

    try:
        document = fitz.open(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF '{path}': {exc}") from exc

    try:
        if document.needs_pass:
            raise RuntimeError(f"PDF '{path}' is password-protected and cannot be ingested.")

        native_text = "\n".join(page.get_text("text", sort=True) for page in document)
        language = detect_document_language(
            path, subject=subject, native_text=native_text,
            declared_language=declared_language,
        )
        pages = [
            extract_page(
                page,
                page_number=index + 1,
                language=language,
                force_ocr=force_ocr,
                dpi=dpi,
                min_native_chars=min_native_chars,
                min_text_on_image_page=min_text_on_image_page,
                image_coverage_threshold=image_coverage_threshold,
            )
            for index, page in enumerate(document)
        ]
        return language, pages
    finally:
        document.close()
