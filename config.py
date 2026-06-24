"""Configuration for PDF RAG Agent"""
import os
from dotenv import load_dotenv

load_dotenv()

# Paths
PDF_DIR = os.getenv("PDF_DIR", "./pdfs")          # Directory containing PDF papers
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
IMAGES_DIR = os.getenv("IMAGES_DIR", "./images")
CACHE_FILE = os.getenv("CACHE_FILE", "./cache/vdb_cache.json")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# LLM — 通义千问 DashScope (OpenAI 兼容格式)
LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-vl-max")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
