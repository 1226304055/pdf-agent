"""Vector Database - Index text and image captions in ChromaDB for retrieval"""
import json
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain.schema import Document
from config import CHROMA_DB_DIR, TOP_K


class PaperVectorDB:
    """Manages vector index for paper text and image descriptions"""
    
    def __init__(self, persist_dir: str = None):
        self.persist_dir = persist_dir or CHROMA_DB_DIR
        self.embedding = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        
        # Load existing DB or create new one
        if Path(self.persist_dir).exists() and any(Path(self.persist_dir).iterdir()):
            self.db = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding
            )
            print(f"Loaded existing DB from {self.persist_dir}")
        else:
            self.db = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embedding
            )
            print(f"Created new DB at {self.persist_dir}")
    
    def _make_docs(self, texts: List[Dict]) -> List[Document]:
        """Convert text dicts to LangChain Documents"""
        docs = []
        for item in texts:
            meta = {k: str(v) for k, v in item.get("metadata", {}).items()}
            docs.append(Document(
                page_content=item["text"],
                metadata=meta
            ))
        return docs
    
    def index_texts(self, text_chunks: List[Dict]):
        """Index paper text chunks"""
        docs = self._make_docs(text_chunks)
        if docs:
            self.db.add_documents(docs)
            print(f"Indexed {len(docs)} text chunks")
    
    def index_captions(self, captions: List[Dict]):
        """Index image captions with source_image_path metadata"""
        docs = []
        for cap in captions:
            meta = {
                "type": "image_caption",
                "source_image_path": cap["image_path"],
                **{k: str(v) for k, v in cap.get("metadata", {}).items()}
            }
            docs.append(Document(
                page_content=cap["caption"],
                metadata=meta
            ))
        if docs:
            self.db.add_documents(docs)
            print(f"Indexed {len(docs)} image captions")
    
    def retrieve(self, query: str, k: int = None) -> Tuple[List[str], List[str], List[str]]:
        """
        Retrieve relevant text and image paths for a query.
        
        Returns:
            texts: relevant text chunks (content strings)
            image_paths: paths to relevant images
            sources: metadata source strings for citation
        """
        if k is None:
            k = TOP_K
        
        results = self.db.similarity_search_with_score(query, k=k)
        
        texts = []
        image_paths = []
        sources = []
        
        for doc, score in results:
            meta = doc.metadata
            source = meta.get("source", "unknown") + f" (p.{meta.get('page', '?')})"
            
            # Check if this is an image caption result
            if meta.get("type") == "image_caption":
                img_path = meta.get("source_image_path", "")
                if img_path and os.path.exists(img_path):
                    image_paths.append(img_path)
                texts.append(f"[Figure description: {doc.page_content}]")
            else:
                texts.append(doc.page_content)
            
            sources.append(source)
        
        # Deduplicate image paths
        image_paths = list(dict.fromkeys(image_paths))
        
        return texts, image_paths, sources


def build_index(texts: List[Dict], captions: List[Dict], persist_dir: str = None) -> PaperVectorDB:
    """Convenience function to build full index from parsed data"""
    vdb = PaperVectorDB(persist_dir)
    
    if texts:
        vdb.index_texts(texts)
    if captions:
        vdb.index_captions(captions)
    
    if persist_dir:
        vdb.db.persist()
    
    return vdb


if __name__ == "__main__":
    # Quick test
    vdb = PaperVectorDB()
    print(f"DB ready. Collection count: {vdb.db._collection.count()}")
    
    # Test retrieval
    test_query = "network architecture"
    texts, img_paths, sources = vdb.retrieve(test_query, k=3)
    print(f"\nTest query: '{test_query}'")
    print(f"Retrieved {len(texts)} texts, {len(img_paths)} images")
    for i, (t, s) in enumerate(zip(texts[:2], sources[:2])):
        print(f"\n--- Result {i+1} (from {s}) ---")
        print(t[:200] + "...")
