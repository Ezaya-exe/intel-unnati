#!/usr/bin/env python3
"""
NCERT PDF Ingestion Pipeline
Extracts text from PDF chapters, chunks them, and ingests into ChromaDB vector store.
"""

import os
import sys
import json
import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ocr.pdf_extractor import extract_pdf_pages
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
BASE_DIR = Path(__file__).parent
RAW_PDFS_DIR = BASE_DIR / "data" / "raw_pdfs"
VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"

# Keep ingestion aligned with the documented .env settings.
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "128"))
if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_SIZE must be positive and CHUNK_OVERLAP must be in [0, CHUNK_SIZE).")

encoding = tiktoken.get_encoding("cl100k_base")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=lambda x: len(encoding.encode(x)),
    separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""]
)

# Chapter header patterns (English and Hindi)
CHAPTER_PATTERNS = [
    r'^Chapter\s+(\d+)',
    r'^CHAPTER\s+(\d+)',
    r'^Unit\s+(\d+)',
    r'^UNIT\s+(\d+)',
    r'^Lesson\s+(\d+)',
    r'^अध्याय\s+(\d+)',
    r'^पाठ\s+(\d+)',
    r'^\d+\.\s+([A-Z][^\.]+)',  # "1. Introduction to..."
]


def detect_chapter_title(text: str) -> Optional[str]:
    """
    Detect chapter/section title from text beginning
    """
    lines = text.strip().split('\n')[:5]  # Check first 5 lines
    
    for line in lines:
        line = line.strip()
        if "\ufffd" in line:
            continue
        for pattern in CHAPTER_PATTERNS:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                # Return the full line as title
                return line[:100]  # Limit length
    
    return None



def extract_text_from_pdf(pdf_path: Path, skip_front_matter: int = 0) -> str:
    """Compatibility helper returning text via native extraction + OCR fallback."""
    _, pages = extract_pdf_pages(pdf_path)
    return "\n\n".join(
        page["text"] for page in pages if page["page_number"] > skip_front_matter
    ).strip()


def parse_filename(filename: str) -> Dict[str, str]:
    """Parse the downloader format and simple names such as grade_8_math_hi."""
    stem = Path(filename).stem
    normalized = re.sub(r"[^a-z0-9]+", "_", stem.casefold()).strip("_")
    parts = normalized.split("_")
    subject_aliases = [
        (("social_science", "social", "sst"), "Social Science"),
        (("mathematics", "math"), "Mathematics"),
        (("science",), "Science"),
        (("english",), "English"),
        (("hindi",), "Hindi"),
        (("sanskrit",), "Sanskrit"),
        (("marathi",), "Marathi"),
        (("evs",), "EVS"),
    ]
    subject = "Unknown"
    subject_position = None
    for aliases, canonical in subject_aliases:
        for alias in aliases:
            alias_parts = alias.split("_")
            for position in range(len(parts) - len(alias_parts) + 1):
                if parts[position:position + len(alias_parts)] == alias_parts:
                    subject, subject_position = canonical, position
                    break
            if subject_position is not None:
                break
        if subject_position is not None:
            break

    # NCERT book codes (e.g. jemh101) are stable source identifiers. Ad-hoc
    # filenames without one retain the full stem as the title.
    chapter_code_match = re.search(r"([a-z]{4}\d{2,})$", stem, re.IGNORECASE)
    chapter_code = chapter_code_match.group(1) if chapter_code_match else "unknown"
    if parts and parts[0] == "grade":
        title = stem
    elif subject_position is not None:
        title_parts = parts[subject_position + 1:]
        if chapter_code_match and title_parts:
            title_parts = title_parts[:-1]
        title = "_".join(title_parts).replace("_", " ").strip() or stem
    else:
        title = stem

    return {
        "subject": subject,
        "title": title,
        "chapter_code": chapter_code,
    }


def process_grade_folder(
    grade_dir: Path,
    grade: int,
    extraction_report: Optional[List[Dict[str, Any]]] = None,
    only_files: Optional[set[str]] = None,
    additional_pdfs: Optional[List[Path]] = None,
) -> List[Dict]:
    """Process all PDFs in a grade folder with chapter-aware chunking"""
    chunks = []
    # Skip prelims/cover files that contain only publication credits
    pdf_files = [p for p in grade_dir.glob("*.pdf") if not p.stem.endswith(("_ps", "_cc"))]
    pdf_files.extend(
        p for p in (additional_pdfs or [])
        if p.is_file() and p.suffix.casefold() == ".pdf"
        and not p.stem.endswith(("_ps", "_cc"))
    )
    if only_files is not None:
        pdf_files = [p for p in pdf_files if p.name in only_files]
    
    if not pdf_files:
        logger.warning(f"No PDF files found in {grade_dir}")
        return chunks
    
    for pdf_path in tqdm(pdf_files, desc=f"Grade {grade}"):
        # Parse metadata from filename
        file_meta = parse_filename(pdf_path.name)
        language, pages = extract_pdf_pages(
            pdf_path,
            subject=file_meta["subject"],
        )
        text = "\n\n".join(page["text"] for page in pages if page["text"])
        if len(text.strip()) < 100:
            raise RuntimeError(
                f"Only {len(text.strip())} characters extracted from {pdf_path}. "
                "Refusing to silently omit this PDF; inspect the extraction report "
                "or install the required Tesseract language data."
            )

        page_audit_rows = {}
        if extraction_report is not None:
            for page in pages:
                page_audit = {
                    "source_file": pdf_path.name,
                    "grade": grade,
                    "subject": file_meta["subject"],
                    "language": language,
                    "indexed": False,
                    "index_skip_reason": None,
                    **{key: value for key, value in page.items() if key != "text"},
                }
                extraction_report.append(page_audit)
                page_audit_rows[page["page_number"]] = page_audit

        # Detect chapter title from document beginning
        chapter_title = detect_chapter_title(text)
        chunk_index = 0

        # Split each physical PDF page separately. A chunk can overlap within
        # its own page, but never crosses a page boundary, so citations remain
        # tied to the page that actually supplied the text.
        for page in pages:
            audit_row = page_audit_rows.get(page["page_number"])
            if page["review_required"]:
                # Low-confidence OCR was previously indexed whenever its raw
                # text happened to exceed 20 characters, allowing OCR noise,
                # blank Notes templates, and empty workbook tables into RAG.
                if audit_row is not None:
                    audit_row["index_skip_reason"] = "low_confidence_extraction"
                logger.warning(
                    "Skipping low-confidence page %s p.%s from vector index",
                    pdf_path.name, page["page_number"],
                )
                continue
            if not page["text"].strip():
                if audit_row is not None:
                    audit_row["index_skip_reason"] = "no_extracted_text"
                continue
            page_chunks = [
                chunk_text for chunk_text in splitter.split_text(page["text"])
                if len(chunk_text.strip()) >= 20
            ]
            if not page_chunks:
                if audit_row is not None:
                    audit_row["index_skip_reason"] = "no_chunk_meets_minimum_length"
                continue
            if audit_row is not None:
                audit_row["indexed"] = True

            for chunk_text in page_chunks:

                if chapter_title and chunk_index > 0:
                    enriched_text = f"[{file_meta['subject']} - {chapter_title}]\n\n{chunk_text}"
                else:
                    enriched_text = chunk_text

                stable_source = f"{grade}|{file_meta['subject']}|{pdf_path.name}|{page['page_number']}|{chunk_index}|{chunk_text}"
                chunk_id = hashlib.sha256(stable_source.encode("utf-8")).hexdigest()[:32]
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": enriched_text,
                    "metadata": {
                        "grade": grade,
                        "subject": file_meta["subject"],
                        "language": language,
                        "textbook": file_meta["title"],
                        "chapter": file_meta["chapter_code"],
                        "chapter_title": chapter_title or "Unknown",
                        "source_file": pdf_path.name,
                        "page_number": page["page_number"],
                        "extraction_method": page["extraction_method"],
                        "ocr_used": page["extraction_method"] == "tesseract_ocr",
                        "chunk_index": chunk_index,
                    },
                })
                chunk_index += 1
    
    return chunks


def ingest_to_vector_store(chunks: List[Dict]):
    """Ingest chunks into ChromaDB vector store"""
    from retrieval.vector_store import NCERTVectorStore
    
    logger.info(f"\n📦 Initializing Vector Store...")
    
    # Delete old data and create fresh
    vector_store = NCERTVectorStore(persist_directory=str(VECTOR_DB_DIR))
    
    # Delete existing collection
    try:
        vector_store.delete_collection()
        logger.info("Deleted old collection")
    except:
        pass
    
    # Reinitialize
    vector_store = NCERTVectorStore(persist_directory=str(VECTOR_DB_DIR))
    
    # Batch the chunks (ChromaDB has a limit)
    batch_size = 500
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        logger.info(f"Ingesting batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
        vector_store.add_chunks(batch)

    # BM25 is persisted separately from Chroma. Rebuild it after replacing the
    # collection so hybrid retrieval cannot mix new vectors with stale lexical IDs.
    vector_store.rebuild_bm25_index()
    
    # Print stats
    stats = vector_store.get_collection_stats()
    logger.info("\n" + "="*60)
    logger.info("📊 Vector Store Statistics:")
    logger.info(f"   Total chunks: {stats['total_chunks']}")
    logger.info(f"   Grades: {stats.get('grades', {})}")
    logger.info(f"   Subjects: {stats.get('subjects', {})}")
    logger.info(f"   Languages: {stats.get('languages', {})}")
    logger.info("="*60)
    
    return stats


def main():
    print("="*60)
    print("🏫 NCERT PDF Ingestion Pipeline")
    print("="*60)
    print(f"\n📁 Source: {RAW_PDFS_DIR}")
    print(f"📦 Target: {VECTOR_DB_DIR}\n")
    
    all_chunks = []
    extraction_report = []
    
    # Process each grade folder
    for grade in range(5, 11):
        grade_dir = RAW_PDFS_DIR / f"grade_{grade}"
        loose_pdfs = [
            path for path in RAW_PDFS_DIR.glob("*.pdf")
            if re.search(rf"(?:^|[_-])(?:grade|class)[_-]?{grade}(?:[_-]|$)", path.stem, re.IGNORECASE)
        ]
        
        if not grade_dir.exists():
            logger.warning(f"Grade {grade} folder not found: {grade_dir}")
            continue
        
        print(f"\n📚 Processing Grade {grade}...")
        chunks = process_grade_folder(
            grade_dir, grade, extraction_report, additional_pdfs=loose_pdfs
        )
        all_chunks.extend(chunks)
        print(f"   ✓ Extracted {len(chunks)} chunks from Grade {grade}")
    
    print(f"\n📊 Total chunks extracted: {len(all_chunks)}")
    
    if not all_chunks:
        logger.error("No chunks extracted! Check PDF files.")
        return
    
    # Save chunks to JSON for debugging
    chunks_file = BASE_DIR / "data" / "processed" / "all_chunks.json"
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_file, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"💾 Saved chunks to: {chunks_file}")

    report_path = BASE_DIR / "data" / "processed" / "extraction_report.json"
    report_summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pdf_pages": len(extraction_report),
        "native_text_pages": sum(p["extraction_method"] == "native_text" for p in extraction_report),
        "ocr_pages": sum(p["extraction_method"] == "tesseract_ocr" for p in extraction_report),
        "pages_requiring_review": sum(p["review_required"] for p in extraction_report),
        "pages_indexed": sum(p.get("indexed", False) for p in extraction_report),
        "pages_excluded_from_index": sum(not p.get("indexed", False) for p in extraction_report),
        "pages": extraction_report,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_summary, f, ensure_ascii=False, indent=2)
    print(f"🧾 Saved page-level extraction audit to: {report_path}")
    if report_summary["pages_requiring_review"]:
        logger.warning(
            "%d pages had little/no extracted text and should be manually reviewed.",
            report_summary["pages_requiring_review"],
        )
    
    # Ingest to vector store
    print("\n🔄 Ingesting to Vector Store...")
    stats = ingest_to_vector_store(all_chunks)
    
    print("\n✅ Ingestion Complete!")
    print(f"   Total documents in DB: {stats['total_chunks']}")


if __name__ == "__main__":
    main()
