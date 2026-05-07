"""
Read all markdown files in data/raw/, split them into ~500-token chunks
with 50-token overlap, and save the result as data/chunks/chunks.jsonl.

Each line of chunks.jsonl is a JSON object:
  {"id": "...", "source_url": "...", "source_file": "...", "text": "..."}
"""
import json
import re
from pathlib import Path
import tiktoken

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/chunks/chunks.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500     # tokens
CHUNK_OVERLAP = 50   # tokens

# Use the same tokenizer OpenAI's embedding model uses
enc = tiktoken.get_encoding("cl100k_base")


def extract_source_url(text: str) -> str:
    """Pull the URL out of the '# Source: ...' header we wrote during scraping."""
    m = re.match(r"# Source: (.+)", text)
    return m.group(1).strip() if m else ""


def chunk_tokens(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of `size` tokens with `overlap` tokens of overlap."""
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunk_text = enc.decode(tokens[start:end])
        chunks.append(chunk_text)
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def main():
    files = sorted(RAW_DIR.glob("*.md"))
    print(f"Chunking {len(files)} files...")

    total_chunks = 0
    with OUT_PATH.open("w") as out:
        for f in files:
            text = f.read_text()
            url = extract_source_url(text)
            chunks = chunk_tokens(text, CHUNK_SIZE, CHUNK_OVERLAP)

            for i, chunk in enumerate(chunks):
                record = {
                    "id": f"{f.stem}__{i:03d}",
                    "source_url": url,
                    "source_file": f.name,
                    "text": chunk,
                }
                out.write(json.dumps(record) + "\n")

            print(f"  {f.name}: {len(chunks)} chunks")
            total_chunks += len(chunks)

    print(f"\nTotal: {total_chunks} chunks -> {OUT_PATH}")


if __name__ == "__main__":
    main()