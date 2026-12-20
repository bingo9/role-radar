"""Plain functions used by agent tools. Kept LLM-free so they're trivially unit-testable."""

import re
from html.parser import HTMLParser

import httpx

_SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.chunks.append(data.strip())


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser.chunks)


async def fetch_page_text(http: httpx.AsyncClient, url: str, max_chars: int) -> str:
    resp = await http.get(url, follow_redirects=True, timeout=20)
    resp.raise_for_status()
    text = html_to_text(resp.text) if "html" in resp.headers.get("content-type", "html") else resp.text
    return text[:max_chars]


def normalize(text: str) -> str:
    """Lowercase, unify quotes/dashes, collapse whitespace, so evidence matching tolerates formatting."""
    text = text.lower()
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "•": " "}))
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,;:\"'-")


def is_grounded(evidence: str, source: str) -> bool:
    """True if `evidence` appears (after normalization) verbatim in `source`."""
    ev = normalize(evidence)
    return bool(ev) and ev in normalize(source)
