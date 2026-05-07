"""
Embed all chunks in data/chunks/chunks.jsonl using OpenAI's
text-embedding-3-small model, and store them in a local Chroma DB
at ./chroma_db.
"""
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()
client = OpenAI()

CHUNKS_PATH = Path("data/chunks/chunks.jsonl")
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "vertex_ai_docs"
EMBED_MODEL = "text-embedding-3-small"  # 1536 dims, cheap and good
BATCH_SIZE = 100  # OpenAI accepts up to 2048 inputs per request, but 100 is plenty


def load_chunks() -> list[dict]:
    chunks = []
    with CHUNKS_PATH.open() as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Get embeddings for a batch of texts."""
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def main():
    print(f"Loading chunks from {CHUNKS_PATH}...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks loaded")

    # Set up Chroma — persistent client writes to disk in CHROMA_DIR
    chroma = chromadb.PersistentClient(path=CHROMA_DIR)

    # Drop existing collection if present (so re-running is idempotent)
    try:
        chroma.delete_collection(COLLECTION_NAME)
        print(f"  cleared existing collection: {COLLECTION_NAME}")
    except Exception:
        pass

    collection = chroma.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Process in batches
    print(f"\nEmbedding {len(chunks)} chunks with {EMBED_MODEL}...")
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        embeddings = embed_batch(texts)

        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {"source_url": c["source_url"], "source_file": c["source_file"]}
                for c in batch
            ],
        )
        print(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    count = collection.count()
    print(f"\nDone. Collection '{COLLECTION_NAME}' has {count} vectors at {CHROMA_DIR}/")


if __name__ == "__main__":
    main()