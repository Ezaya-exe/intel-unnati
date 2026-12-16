
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import os
from pathlib import Path
import tiktoken
from dotenv import load_dotenv

load_dotenv()

class NCERTChunker:
    def __init__(self, chunk_size=None, chunk_overlap=None):
        self.chunk_size = int(chunk_size if chunk_size is not None else os.environ.get("CHUNK_SIZE", "512"))
        self.chunk_overlap = int(chunk_overlap if chunk_overlap is not None else os.environ.get("CHUNK_OVERLAP", "128"))
        if self.chunk_size <= 0 or self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_size must be positive and chunk_overlap must be in [0, chunk_size).")
        
        # Initialize tokenizer
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Custom separators for NCERT structure
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=lambda x: len(self.encoding.encode(x)),
            separators=[
                "\n\n\n",  # Chapter breaks
                "\n\n",    # Section breaks
                "\n",      # Paragraph breaks
                ". ",      # Sentence breaks
                " ",       # Word breaks
                ""
            ]
        )
    
    def create_chunks(self, ocr_json_path):
        """Create chunks from OCR output"""
        
        with open(ocr_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        metadata = data['metadata']
        chunks = []
        
        # Split one physical page at a time. This prevents overlap from a
        # neighboring page being mislabeled as a citation to the first page.
        idx = 0
        for page in data['pages']:
            if page.get('review_required'):
                continue
            if not page.get('text', '').strip():
                continue
            for chunk_text in self.splitter.split_text(page['text']):
                chunk_data = {
                    "chunk_id": f"{metadata['grade']}_{metadata['subject']}_{metadata['language']}_{Path(metadata.get('source_file', metadata['title'])).stem}_p{page['page_number']}_chunk_{idx}",
                    "text": chunk_text,
                    "metadata": {
                        "grade": metadata['grade'],
                        "subject": metadata['subject'],
                        "language": metadata['language'],
                        "textbook": metadata['title'],
                        "source_file": metadata.get('source_file', ''),
                        "page_number": page['page_number'],
                        "chunk_index": idx,
                        "extraction_method": page.get('extraction_method', 'unknown'),
                        "ocr_used": page.get('extraction_method') == 'tesseract_ocr',
                    }
                }
                chunks.append(chunk_data)
                idx += 1

        return chunks
    
    def _find_page_number(self, position, page_mapping):
        """Find page number for given text position"""
        for page_num, (start, end) in page_mapping.items():
            if start <= position < end:
                return page_num
        return 1  # Default to first page

def main():
    chunker = NCERTChunker()
    
    ocr_dir = Path("data/processed/ocr_output")
    output_dir = Path("data/processed/chunks")
    output_dir.mkdir(exist_ok=True)
    
    for ocr_file in ocr_dir.glob("*.json"):
        print(f"\n📄 Chunking: {ocr_file.name}")
        
        chunks = chunker.create_chunks(str(ocr_file))
        
        # Save chunks
        output_file = output_dir / ocr_file.name.replace('.json', '_chunks.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Created {len(chunks)} chunks → {output_file}")

if __name__ == "__main__":
    main()
