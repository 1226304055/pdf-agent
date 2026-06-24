"""Image Captioning - Generate text descriptions for figures using VLM"""
import json
import base64
from pathlib import Path
from typing import List, Dict, Optional
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, IMAGES_DIR

# System prompt for figure understanding
SYSTEM_PROMPT = """You are a computer vision expert analyzing figures from academic papers.
Describe each figure in detail, covering:
1. What type of figure it is (architecture diagram, result table, loss curve, etc.)
2. The key components, data flow, or trends shown
3. Important labels, axes, legends, or annotations
4. The main takeaway or conclusion from this figure

Be concise but thorough. Your description will be searched by an information retrieval system."""


def encode_image(image_path: str) -> str:
    """Read image and convert to base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def generate_caption(image_path: str, client: Optional[OpenAI] = None) -> str:
    """Generate a text description of an image using VLM"""
    if client is None:
        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    
    base64_image = encode_image(image_path)
    
    # Determine media type from extension
    ext = Path(image_path).suffix.lower()
    media_type = f"image/{ext[1:]}" if ext[1:] else "image/png"
    if media_type == "image/jpg":
        media_type = "image/jpeg"
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this figure from a research paper in detail."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=512,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        return f"[Caption generation failed: {e}]"


def batch_caption(image_paths: List[Dict], output_file: str = None) -> List[Dict]:
    """Generate captions for all extracted images"""
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    captions = []
    
    for img_item in image_paths:
        img_path = img_item["path"]
        print(f"Captioning: {Path(img_path).name} ...")
        
        caption = generate_caption(img_path, client)
        
        entry = {
            "image_path": img_path,
            "caption": caption,
            "metadata": img_item["metadata"]
        }
        captions.append(entry)
        print(f"  -> Done ({len(caption)} chars)")
    
    # Save to JSON if output file specified
    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(captions, f, ensure_ascii=False, indent=2)
        print(f"Captions saved to {output_file}")
    
    return captions


if __name__ == "__main__":
    # Test: load from a previously saved image list, or parse first
    print("See pdf_parser.py first, then run this script.")
    print("Usage:")
    print("  1. python pdf_parser.py  -> generates images/")
    print("  2. python image_caption.py -> captions all images")
