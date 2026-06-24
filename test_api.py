"""Test script for Paper RAG Agent API"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    r = requests.get(f"{BASE_URL}/health")
    print(f"[Health] {r.status_code} - {r.json()}")
    return r.json()

def test_index(pdf_dir="./pdfs"):
    r = requests.post(f"{BASE_URL}/index", json={"pdf_dir": pdf_dir})
    print(f"[Index] {r.status_code} - {r.json()}")
    return r.json()

def test_ask(query):
    r = requests.post(f"{BASE_URL}/ask", json={"message": query, "k": 5})
    data = r.json()
    print(f"[Ask] Query: {query}")
    print(f"  Response: {data['response'][:200]}...")
    print(f"  Sources: {data['sources']}")
    print(f"  Images: {data['image_paths']}")
    return data

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "health":
        test_health()
    elif len(sys.argv) > 1 and sys.argv[1] == "index":
        pdf_dir = sys.argv[2] if len(sys.argv) > 2 else "./pdfs"
        test_index(pdf_dir)
    elif len(sys.argv) > 1 and sys.argv[1] == "ask":
        query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "What is this paper about?"
        test_ask(query)
    else:
        print("Usage:")
        print("  python test_api.py health           # Check server status")
        print("  python test_api.py index [pdf_dir]  # Index papers")
        print("  python test_api.py ask <query>      # Ask a question")
        print("\nOr run sequentially:")
        print("  python test_api.py health")
        print("  python test_api.py index ./pdfs")
        print('  python test_api.py ask "What backbone did they use?"')
