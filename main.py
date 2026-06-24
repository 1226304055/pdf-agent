"""FastAPI Server - RAG endpoint for paper Q&A with image support"""
import os
import base64
import json
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, TOP_K
from vector_db import PaperVectorDB, build_index
from pdf_parser import batch_parse
from image_caption import batch_caption

app = FastAPI(title="Paper RAG Agent", version="1.0")

# Global state
vdb: Optional[PaperVectorDB] = None
llm_client: Optional[OpenAI] = None

# --- Models ---

class QueryRequest(BaseModel):
    message: str
    k: int = TOP_K

class QueryResponse(BaseModel):
    response: str
    sources: List[str]
    image_paths: List[str]

class IndexRequest(BaseModel):
    pdf_dir: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    indexed_papers: int

# --- Helpers ---

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def get_media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".jpg" or ext == ".jpeg":
        return "image/jpeg"
    elif ext == ".png":
        return "image/png"
    elif ext == ".gif":
        return "image/gif"
    return "image/png"

SYSTEM_PROMPT = """You are a medical paper analysis assistant. 
Answer the user's question based on the provided context (text + images).
Always cite the source (paper name and page number) when referencing specific content.
If the question cannot be answered from the provided context, say so clearly."""

# --- Endpoints ---

@app.on_event("startup")
async def startup():
    global vdb, llm_client
    vdb = PaperVectorDB()
    llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        indexed_papers=vdb.db._collection.count() if vdb else 0
    )

@app.post("/index", response_model=dict)
async def index_papers(req: IndexRequest):
    """Parse PDFs, caption images, and build vector index"""
    global vdb
    
    texts, images = batch_parse(req.pdf_dir)
    if not texts and not images:
        return {"status": "warning", "message": "No PDFs found in directory"}
    
    # Caption images
    captions = batch_caption(images)
    
    # Build index
    vdb = build_index(texts, captions)
    
    return {
        "status": "ok",
        "text_chunks": len(texts),
        "images_found": len(images),
        "images_captioned": len(captions)
    }

@app.post("/ask")
async def ask(req: QueryRequest):
    """Answer a question using RAG with image support"""
    if not vdb:
        raise HTTPException(400, "Vector DB not initialized. Call /index first.")
    
    # 1. Retrieve relevant content
    texts, image_paths, sources = vdb.retrieve(req.message, k=req.k)
    
    if not texts:
        return QueryResponse(
            response="No relevant context found in the indexed papers.",
            sources=[],
            image_paths=[]
        )
    
    # 2. Build context
    context_text = "\n\n".join([
        f"[Source: {s}]\n{t}" for t, s in zip(texts, sources)
    ])
    
    # 3. Build messages with images
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Context from papers:\n{context_text}\n\n---\n\nQuestion: {req.message}\n\nPlease answer based on the context and images provided."
                }
            ]
        }
    ]
    
    # Attach retrieved images
    for img_path in image_paths[:3]:  # limit to 3 images per request
        try:
            b64 = encode_image(img_path)
            media_type = get_media_type(img_path)
            messages[-1]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{b64}"
                }
            })
        except Exception:
            pass
    
    # 4. Generate answer
    try:
        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=1024,
            temperature=0.3,
            stream=False
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Generation failed: {str(e)}"
    
    # Remove duplicate image paths
    unique_images = list(dict.fromkeys(image_paths))
    unique_sources = list(dict.fromkeys(sources))
    
    return QueryResponse(
        response=answer,
        sources=unique_sources,
        image_paths=unique_images
    )


# --- Entry point ---

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
