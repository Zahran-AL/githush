"""Fetch the curated GitHub Docs pages and replace the local search index."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit

import numpy as np
import requests
from bs4 import BeautifulSoup, Comment, Tag

from rag import EMBED_MODEL, INDEX_PATH, ROOT, Chunk, RagError, embed

CHUNK_WORDS = 240
OVERLAP_WORDS = 30
BATCH_SIZE = 16
BLOCKS = {"p", "pre", "li", "tr"}
BLOCK_CONTAINERS = {"div", "figure", "ol", "ul", "table", "tbody", "thead", "tfoot"}


def section_chunks(
    title: str, section: str, url: str, blocks: list[str],
) -> list[Chunk]:
    chunks = []
    pending = []
    words = 0
    for block in blocks:
        block_words = block.split()
        if words + len(block_words) > CHUNK_WORDS and pending:
            chunks.append(Chunk(title, section, url, "\n\n".join(pending)))
            tail = list(re.finditer(r"\S+", pending[-1]))[-OVERLAP_WORDS:]
            pending = [pending[-1][tail[0].start():]]
            words = len(tail)
        if words + len(block_words) > CHUNK_WORDS:
            combined = "\n\n".join([*pending, block])
            spans = list(re.finditer(r"\S+", combined))
            step = CHUNK_WORDS - OVERLAP_WORDS
            start = 0
            while len(spans) - start > CHUNK_WORDS:
                text = combined[spans[start].start():spans[start + CHUNK_WORDS - 1].end()]
                chunks.append(Chunk(title, section, url, text))
                start += step
            pending = [combined[spans[start].start():]]
            words = len(spans) - start
        else:
            pending.append(block)
            words += len(block_words)
    if pending:
        chunks.append(Chunk(title, section, url, "\n\n".join(pending)))
    return chunks


def item_text(node: Tag) -> str:
    parts = []
    inline = []
    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, Tag) and child.name in BLOCKS | BLOCK_CONTAINERS | {"br"}:
            if text := " ".join("".join(inline).split()):
                parts.append(text)
            inline.clear()
            if child.name in BLOCKS:
                parts.append(block_text(child))
            elif child.name in BLOCK_CONTAINERS:
                parts.append(item_text(child))
        else:
            inline.append(child.get_text() if isinstance(child, Tag) else str(child))
    if text := " ".join("".join(inline).split()):
        parts.append(text)
    return "\n".join(filter(None, parts))


def block_text(node: Tag) -> str:
    if node.name == "pre":
        return node.get_text().strip()
    if node.name == "tr":
        return " | ".join(cell.get_text(" ", strip=True) for cell in node.find_all(["th", "td"]))
    text = item_text(node) if node.name == "li" else " ".join(node.get_text(" ", strip=True).split())
    if node.name == "li" and node.parent.name == "ol":
        number = int(node.parent.get("start", "1")) + len(node.find_previous_siblings("li"))
        return f"{number}. {text}" if text else ""
    return text


def parse_article(html: str, url: str) -> list[Chunk]:
    soup = BeautifulSoup(html, "html.parser")
    heading = soup.select_one("#title-h1")
    body = soup.select_one("#article-contents .markdown-body")
    if not heading or not body:
        raise RagError(f"Could not locate the article content at {url}.")

    title = heading.get_text(" ", strip=True)
    section = "Overview"
    section_url = url
    intro = soup.select_one("#article-intro ._page-intro")
    blocks = [intro.get_text(" ", strip=True)] if intro and intro.get_text(strip=True) else []
    chunks = []
    for node in body.find_all(["h2", "h3", "h4", *BLOCKS]):
        if node.find_parent(list(BLOCKS)):
            continue
        if node.name in {"h2", "h3", "h4"} and node.get("id"):
            chunks.extend(section_chunks(title, section, section_url, blocks))
            section = node.get_text(" ", strip=True)
            section_url = f"{url}#{quote(node['id'])}"
            blocks = []
        elif node.name in BLOCKS and (text := block_text(node)):
            blocks.append(text)
    chunks.extend(section_chunks(title, section, section_url, blocks))
    if not chunks:
        raise RagError(f"No article text found at {url}.")
    return chunks


def fetch_article(url: str) -> list[Chunk]:
    try:
        response = requests.get(url, timeout=(5, 30))
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RagError(f"Could not download {url}: {exc}") from exc
    final_url = urlsplit(response.url)
    if final_url.scheme != "https" or final_url.netloc != "docs.github.com":
        raise RagError(f"Unexpected redirect for {url}: {response.url}")
    return parse_article(response.text, f"https://docs.github.com{final_url.path}")


def build_index(sources_path: Path = ROOT / "sources.txt", index_path: Path = INDEX_PATH) -> None:
    lines = (line.strip() for line in sources_path.read_text(encoding="utf-8").splitlines())
    urls = list(dict.fromkeys(line for line in lines if line and not line.startswith("#")))
    if not urls:
        raise RagError(f"No article URLs in {sources_path.name}.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        chunks = [chunk for article in pool.map(fetch_article, urls) for chunk in article]
    print(f"Fetched {len(urls)} articles. Embedding {len(chunks)} passages...", flush=True)
    texts = [f"{chunk.title}\n{chunk.section}\n{chunk.text}" for chunk in chunks]
    vectors = np.concatenate([
        embed(texts[start:start + BATCH_SIZE])
        for start in range(0, len(texts), BATCH_SIZE)
    ])
    metadata = json.dumps({
        "embedding_model": EMBED_MODEL,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunks": [asdict(chunk) for chunk in chunks],
    })

    # A failed refresh leaves the previous index readable.
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=index_path.parent, suffix=".npz", delete=False) as output:
            temporary = Path(output.name)
            np.savez_compressed(output, vectors=vectors, metadata=metadata)
        replace(temporary, index_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Indexed {len(chunks)} chunks in {index_path}.")


if __name__ == "__main__":
    try:
        build_index()
    except (OSError, RagError) as error:
        raise SystemExit(f"Ingestion failed: {error}") from error
