"""
Scrape a list of Vertex AI documentation pages and save them as
clean markdown files in data/raw/.
"""
import time
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify

# Curated starting set — focused on Gemini, agents, and deployment.
# We'll expand later. ~30 pages is plenty for Phase 1.
URLS = [
    "https://cloud.google.com/vertex-ai/docs/start/introduction-unified-platform",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/overview",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/learn/models",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/overview",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/overview",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/deploy",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/grounding/overview",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/learn/prompts/introduction-prompt-design",
    "https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings",
    "https://cloud.google.com/vertex-ai/docs/predictions/get-predictions",
    "https://cloud.google.com/vertex-ai/docs/predictions/get-online-predictions",
    "https://cloud.google.com/vertex-ai/docs/predictions/use-private-endpoints",
    "https://cloud.google.com/vertex-ai/docs/general/deployment",
    "https://cloud.google.com/vertex-ai/docs/training/overview",
    "https://cloud.google.com/vertex-ai/docs/pipelines/introduction",
    "https://cloud.google.com/vertex-ai/docs/featurestore/overview",
    "https://cloud.google.com/vertex-ai/docs/vector-search/overview",
    "https://cloud.google.com/vertex-ai/docs/workbench/introduction",
    "https://cloud.google.com/vertex-ai/docs/model-monitoring/overview",
]

OUT_DIR = Path("data/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def url_to_filename(url: str) -> str:
    """Turn a URL into a safe filename."""
    slug = url.replace("https://cloud.google.com/", "").replace("/", "_")
    return f"{slug}.md"


def scrape(url: str) -> str | None:
    """Fetch a page and convert its main content area to markdown."""
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        print(f"  ERROR fetching {url}: {e}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    # Google Cloud docs put the main content inside <article> or main.devsite-article
    article = soup.find("article") or soup.find("main")
    if not article:
        print(f"  WARN: no <article> found at {url}")
        return None

    # Strip nav, footer, sidebar elements that snuck in
    for tag in article.find_all(["nav", "aside", "footer", "script", "style"]):
        tag.decompose()

    md = markdownify(str(article), heading_style="ATX")
    return f"# Source: {url}\n\n{md}"


def main():
    print(f"Scraping {len(URLS)} pages...")
    for i, url in enumerate(URLS, 1):
        filename = url_to_filename(url)
        out_path = OUT_DIR / filename
        if out_path.exists():
            print(f"[{i}/{len(URLS)}] SKIP (exists): {filename}")
            continue

        print(f"[{i}/{len(URLS)}] {url}")
        content = scrape(url)
        if content:
            out_path.write_text(content)
            print(f"  saved -> {out_path} ({len(content):,} chars)")
        time.sleep(1)  # Be polite to Google's servers

    print(f"\nDone. Files in {OUT_DIR}/")


if __name__ == "__main__":
    main()