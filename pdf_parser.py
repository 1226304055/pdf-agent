"""PDF Parser - Extract text and images from PDF papers using PyMuPDF"""
import fitz  # PyMuPDF
import os
from pathlib import Path
from typing import List, Dict, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import PDF_DIR, IMAGES_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def parse_pdf(pdf_path: str) -> Tuple[List[str], List[str]]:
    """
    Extract text chunks and images from a PDF file.
    
    Returns:
        text_chunks: list of text segments
        image_paths: list of paths to extracted images
    """
    pdf_name = Path(pdf_path).stem
    doc = fitz.open(pdf_path)
    
    text_chunks = []
    image_paths = []
    
    # Ensure images directory exists
    images_out = Path(IMAGES_DIR) / pdf_name
    images_out.mkdir(parents=True, exist_ok=True)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # --- Extract text ---
        page_text = page.get_text().strip()
        if page_text:
            text_chunks.append({
                "text": page_text,
                "metadata": {
                    "source": pdf_name,
                    "page": page_num + 1,
                    "type": "text"
                }
            })
        
        # --- Extract images ---
        image_list = page.get_images(full=True)
        for img_idx, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]
            
            # Filter out very small images (likely icons/decorations)
            if len(image_bytes) < 5000:  # < 5KB
                continue
            
            img_filename = f"page{page_num + 1:03d}_img{img_idx + 1:02d}.{image_ext}"
            img_path = images_out / img_filename
            
            with open(img_path, "wb") as f:
                f.write(image_bytes)
            
            image_paths.append({
                "path": str(img_path),
                "metadata": {
                    "source": pdf_name,
                    "page": page_num + 1,
                    "type": "image"
                }
            })
    
    doc.close()
    
    # Split text into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunked_texts = []
    for tc in text_chunks:
        sub_chunks = splitter.split_text(tc["text"])
        for sc in sub_chunks:
            chunked_texts.append({
                "text": sc,
                "metadata": {**tc["metadata"]}
            })
    
    return chunked_texts, image_paths


def batch_parse(pdf_dir: str = None) -> Tuple[List[Dict], List[Dict]]:
    """Parse all PDFs in a directory"""
    if pdf_dir is None:
        pdf_dir = PDF_DIR
    
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.exists():
        print(f"Directory {pdf_dir} does not exist. Creating it.")
        pdf_dir.mkdir(parents=True, exist_ok=True)
        return [], []
    
    all_texts = []
    all_images = []
    
    for pdf_file in sorted(pdf_dir.glob("*.pdf")):
        print(f"Parsing: {pdf_file.name} ...")
        try:
            texts, images = parse_pdf(str(pdf_file))
            all_texts.extend(texts)
            all_images.extend(images)
            print(f"  -> {len(texts)} text chunks, {len(images)} images extracted")
        except Exception as e:
            print(f"  -> ERROR: {e}")
    
    return all_texts, all_images


if __name__ == "__main__":
    texts, images = batch_parse()
    print(f"\nTotal: {len(texts)} text chunks, {len(images)} images")
