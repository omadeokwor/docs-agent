"""
Ask a question about the Vertex AI docs.

Usage:
  python query.py "How do I deploy an agent to Agent Engine?"
"""
import sys
import textwrap
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()
client = OpenAI()

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "vertex_ai_docs"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5  # how many chunks to retrieve


def embed_query(text: str) -> list[float]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    chroma = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma.get_collection(COLLECTION_NAME)

    q_embedding = embed_query(question)
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=k,
    )

    # Flatten Chroma's results into a list of dicts
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"text": doc, "url": meta["source_url"], "distance": dist})
    return hits


def build_prompt(question: str, hits: list[dict]) -> str:
    sources_block = "\n\n".join(
        f"[Source {i+1}] {h['url']}\n{h['text']}"
        for i, h in enumerate(hits)
    )
    return textwrap.dedent(f"""
        You are answering questions about the Google Vertex AI documentation.
        Use ONLY the sources below. If the answer is not in them, say so.
        Cite your sources inline as [Source N].

        SOURCES:
        {sources_block}

        QUESTION: {question}

        Answer:
    """).strip()


def answer(question: str) -> str:
    hits = retrieve(question)
    prompt = build_prompt(question, hits)

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.choices[0].message.content

    # Append unique source URLs at the end
    unique_urls = []
    for h in hits:
        if h["url"] not in unique_urls:
            unique_urls.append(h["url"])

    sources_footer = "\n\nSources:\n" + "\n".join(
        f"  [{i+1}] {u}" for i, u in enumerate(unique_urls)
    )
    return text + sources_footer


def main():
    if len(sys.argv) < 2:
        print('Usage: python query.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"Q: {question}\n")
    print(answer(question))


if __name__ == "__main__":
    main()