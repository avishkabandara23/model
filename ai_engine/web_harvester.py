"""Autonomous, polite internet knowledge harvester (Wikipedia, DuckDuckGo, ArXiv, Web URLs)."""

from __future__ import annotations

import random
import re
import urllib.parse
import urllib.robotparser
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import httpx
from bs4 import BeautifulSoup

from .config import AIConfig, CONFIG

ANTI_BOT_MARKERS = (
    "verify you are human",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "enable javascript and cookies to continue",
    "access denied",
    "just a moment...",
)

SKIP_WIKI_LINK_PATTERNS = re.compile(
    r"^(?:\d|ISBN|ISSN|DOI|PMID|OCLC|S2CID|Wayback Machine|Bibcode|Main Page|"
    r"List of|Lists of|Index of|Outline of|Glossary of|Timeline of|"
    r"Help:|Portal:|Special:|Wikipedia:|File:|Category:|Template:|Talk:)",
    re.IGNORECASE,
)


@dataclass
class HarvestedDocument:
    url: str
    title: str
    source: str
    topic: str
    summary: str
    sections: list[tuple[str, str]]
    discovered_topics: list[str] = field(default_factory=list)


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"\[[0-9]+\]", "", text)  # remove citation brackets like [1]
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class WebHarvester:
    """Fetches clean educational text from open internet sources without external AI APIs."""

    def __init__(self, config: AIConfig = CONFIG) -> None:
        self.config = config
        self._robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/json,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

    def harvest(self, topic_or_url: str) -> list[HarvestedDocument]:
        """Harvest clean documents for either a direct URL or a search topic."""
        query = topic_or_url.strip()
        if not query:
            return []

        if query.startswith(("http://", "https://")):
            doc = self.fetch_url(query, topic=query)
            return [doc] if doc else []

        results: list[HarvestedDocument] = []

        # 1. Wikipedia (structured encyclopedic article + topic graph discovery)
        wiki_docs = self._harvest_wikipedia(query, max_articles=1)
        results.extend(wiki_docs)

        # 2. DuckDuckGo Instant Answer summary (if available and distinct)
        ddg_doc = self._harvest_duckduckgo_instant(query)
        if ddg_doc:
            results.append(ddg_doc)

        # 3. Open Web Article via Hacker News Algolia search (reads real public articles)
        web_doc = self._harvest_public_web_article(query)
        if web_doc:
            results.append(web_doc)

        # 4. ArXiv research summary for science/tech/math queries
        if len(results) < 2:
            arxiv_doc = self._harvest_arxiv(query)
            if arxiv_doc:
                results.append(arxiv_doc)

        return results

    def _is_allowed_by_robots(self, client: httpx.Client, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            rp = urllib.robotparser.RobotFileParser()
            try:
                resp = client.get(robots_url, timeout=4.0)
                if resp.status_code == 200 and "text" in resp.headers.get("content-type", ""):
                    rp.parse(resp.text.splitlines())
                    self._robots_cache[origin] = rp
                elif resp.status_code in (401, 403):
                    self._robots_cache[origin] = None
                    return False
                else:
                    # Standard RFC 9309: missing robots.txt (404) allows polite crawling
                    rp.parse([])
                    self._robots_cache[origin] = rp
            except Exception:
                rp.parse([])
                self._robots_cache[origin] = rp

        cached = self._robots_cache.get(origin)
        if cached is None:
            return False
        return cached.can_fetch(self.config.user_agent, url)

    def fetch_url(self, url: str, topic: str = "") -> HarvestedDocument | None:
        """Politely fetch and extract clean article sections from a public web page."""
        try:
            with httpx.Client(
                headers=self._headers,
                follow_redirects=True,
                timeout=self.config.http_timeout_sec,
            ) as client:
                if not self._is_allowed_by_robots(client, url):
                    return None

                resp = client.get(url)
                if resp.status_code != 200:
                    return None

                ctype = resp.headers.get("content-type", "").lower()
                if "text/html" not in ctype and "text/plain" not in ctype:
                    return None

                raw_html = resp.text
                if len(raw_html) < 250:
                    return None

                lower_sample = raw_html[:6000].lower()
                if any(marker in lower_sample for marker in ANTI_BOT_MARKERS):
                    # Never attempt to bypass anti-bot or human verification pages
                    return None

                if "text/plain" in ctype:
                    clean = _clean_whitespace(raw_html[:12000])
                    if len(clean) < 120:
                        return None
                    title = urllib.parse.urlparse(url).netloc
                    summary = clean[:600]
                    return HarvestedDocument(
                        url=str(resp.url),
                        title=title,
                        source="web",
                        topic=topic or title,
                        summary=summary,
                        sections=[("Article", clean)],
                    )

                return self._parse_html_article(str(resp.url), raw_html, topic)
        except Exception:
            return None

    def _parse_html_article(
        self, url: str, html: str, topic: str
    ) -> HarvestedDocument | None:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(
            ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe"]
        ):
            tag.decompose()

        title_el = soup.find("h1") or soup.find("title")
        title = _clean_whitespace(title_el.get_text(" ")) if title_el else urllib.parse.urlparse(url).netloc
        title = title[:160] if title else "Web Article"

        root = soup.find("article") or soup.find("main") or soup.body or soup
        sections: list[tuple[str, str]] = []
        current_heading = "Overview"
        current_paras: list[str] = []

        for el in root.find_all(["h2", "h3", "p"]):
            if el.name in ("h2", "h3"):
                if current_paras:
                    joined = "\n\n".join(current_paras)
                    if len(joined) >= 80:
                        sections.append((current_heading, joined))
                    current_paras = []
                heading_text = _clean_whitespace(el.get_text(" "))
                if 2 <= len(heading_text) <= 90:
                    current_heading = heading_text
            elif el.name == "p":
                p_text = _clean_whitespace(el.get_text(" "))
                if len(p_text) >= 55:
                    current_paras.append(p_text)
                    if sum(len(x) for x in current_paras) > 2200:
                        sections.append((current_heading, "\n\n".join(current_paras)))
                        current_paras = []
            if len(sections) >= 8:
                break

        if current_paras and len(sections) < 8:
            joined = "\n\n".join(current_paras)
            if len(joined) >= 80:
                sections.append((current_heading, joined))

        if not sections:
            return None

        summary = sections[0][1][:650]
        return HarvestedDocument(
            url=url,
            title=title,
            source="web",
            topic=topic or title,
            summary=summary,
            sections=sections,
        )

    def _harvest_wikipedia(
        self, query: str, max_articles: int = 1, timeout_sec: float | None = None
    ) -> list[HarvestedDocument]:
        api_url = "https://en.wikipedia.org/w/api.php"
        docs: list[HarvestedDocument] = []
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        try:
            with httpx.Client(
                headers=self._headers, timeout=req_timeout
            ) as client:
                search_resp = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": max_articles,
                        "format": "json",
                    },
                )
                if search_resp.status_code != 200:
                    return []
                hits = search_resp.json().get("query", {}).get("search", [])
                for hit in hits[:max_articles]:
                    page_title = hit.get("title")
                    if not page_title:
                        continue
                    page_resp = client.get(
                        api_url,
                        params={
                            "action": "query",
                            "prop": "extracts|links",
                            "titles": page_title,
                            "explaintext": 1,
                            "exsectionformat": "wiki",
                            "plnamespace": 0,
                            "pllimit": 20,
                            "redirects": 1,
                            "format": "json",
                        },
                    )
                    if page_resp.status_code != 200:
                        continue

                    pages = page_resp.json().get("query", {}).get("pages", {})
                    for page in pages.values():
                        extract = page.get("extract", "")
                        resolved_title = page.get("title", page_title)
                        if not extract or len(extract) < 120:
                            continue

                        sections = self._parse_wiki_sections(extract)
                        if not sections:
                            continue

                        links = [
                            lnk.get("title", "")
                            for lnk in page.get("links", [])
                            if lnk.get("title")
                            and len(lnk["title"]) >= 4
                            and not SKIP_WIKI_LINK_PATTERNS.search(lnk["title"])
                        ]
                        random.shuffle(links)
                        discovered = links[: self.config.max_discovered_topics_per_page]
                        wiki_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
                            resolved_title.replace(" ", "_")
                        )
                        summary = sections[0][1][:650]
                        docs.append(
                            HarvestedDocument(
                                url=wiki_url,
                                title=resolved_title,
                                source="wikipedia",
                                topic=query,
                                summary=summary,
                                sections=sections[:8],
                                discovered_topics=discovered,
                            )
                        )
        except Exception:
            return docs
        return docs

    def _parse_wiki_sections(self, extract: str) -> list[tuple[str, str]]:
        """Split Wikipedia plaintext extract (`== Heading ==`) into clean sections."""
        skip_headings = {
            "see also",
            "references",
            "external links",
            "further reading",
            "notes",
            "bibliography",
            "citations",
        }
        parts = re.split(r"\n(={2,3}\s*[^=\n]+\s*={2,3})\n", extract)
        sections: list[tuple[str, str]] = []

        lead = _clean_whitespace(parts[0])
        if len(lead) >= 80:
            sections.append(("Overview", lead[:2200]))

        for idx in range(1, len(parts) - 1, 2):
            raw_heading = parts[idx].strip("= ").strip()
            body = _clean_whitespace(parts[idx + 1])
            if raw_heading.lower() in skip_headings:
                continue
            if len(body) >= 90:
                sections.append((raw_heading, body[:2200]))
            if len(sections) >= 8:
                break
        return sections

    def _harvest_duckduckgo_instant(self, query: str) -> HarvestedDocument | None:
        try:
            with httpx.Client(
                headers=self._headers, timeout=self.config.http_timeout_sec
            ) as client:
                resp = client.get(
                    "https://api.duckduckgo.com/",
                    params={
                        "q": query,
                        "format": "json",
                        "no_html": 1,
                        "skip_disambig": 1,
                    },
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                abstract = _clean_whitespace(data.get("AbstractText") or "")
                heading = _clean_whitespace(data.get("Heading") or query)
                abs_url = data.get("AbstractURL") or ""
                # Skip if it's just the exact Wikipedia URL we already fetched
                if "wikipedia.org" in abs_url.lower():
                    abs_url = ""

                related_lines: list[str] = []
                discovered: list[str] = []
                for item in data.get("RelatedTopics", [])[:6]:
                    if isinstance(item, dict) and item.get("Text"):
                        txt = _clean_whitespace(item["Text"])
                        if len(txt) >= 40:
                            related_lines.append(txt)
                        first_url = item.get("FirstURL", "")
                        if first_url:
                            slug = urllib.parse.unquote(first_url.rsplit("/", 1)[-1]).replace("_", " ")
                            if 2 < len(slug) < 60:
                                discovered.append(slug)

                if len(abstract) < 80 and not related_lines:
                    return None

                sections: list[tuple[str, str]] = []
                if len(abstract) >= 80:
                    sections.append(("Summary", abstract))
                if related_lines:
                    sections.append(("Key Facts", "\n".join(f"- {line}" for line in related_lines)))

                if not sections:
                    return None

                doc_url = abs_url or f"https://duckduckgo.com/?q={urllib.parse.quote_plus(query)}"
                return HarvestedDocument(
                    url=doc_url,
                    title=f"{heading} (Web Summary)",
                    source="duckduckgo",
                    topic=query,
                    summary=sections[0][1][:500],
                    sections=sections,
                    discovered_topics=discovered[:3],
                )
        except Exception:
            return None

    def _harvest_public_web_article(self, query: str) -> HarvestedDocument | None:
        """Find a high-signal public web article via HN Algolia open index and read it politely."""
        try:
            with httpx.Client(
                headers=self._headers, timeout=self.config.http_timeout_sec
            ) as client:
                resp = client.get(
                    "https://hn.algolia.com/api/v1/search",
                    params={"query": query, "tags": "story", "hitsPerPage": 4},
                )
                if resp.status_code != 200:
                    return None
                hits = resp.json().get("hits", [])
                for hit in hits:
                    target_url = hit.get("url")
                    if not target_url or not target_url.startswith(("http://", "https://")):
                        continue
                    if any(ext in target_url.lower() for ext in (".pdf", "youtube.com", "twitter.com", "x.com")):
                        continue
                    doc = self.fetch_url(target_url, topic=query)
                    if doc:
                        return doc
        except Exception:
            return None
        return None

    def _harvest_arxiv(self, query: str) -> HarvestedDocument | None:
        """Fetch open-access scientific paper abstracts from ArXiv API."""
        try:
            with httpx.Client(
                headers=self._headers, timeout=self.config.http_timeout_sec
            ) as client:
                resp = client.get(
                    "https://export.arxiv.org/api/query",
                    params={
                        "search_query": f"all:{query}",
                        "start": 0,
                        "max_results": 2,
                    },
                )
                if resp.status_code != 200:
                    return None
                root = ET.fromstring(resp.text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                entries = root.findall("atom:entry", ns)
                sections: list[tuple[str, str]] = []
                first_url = ""
                for entry in entries:
                    title_el = entry.find("atom:title", ns)
                    summary_el = entry.find("atom:summary", ns)
                    id_el = entry.find("atom:id", ns)
                    if title_el is None or summary_el is None:
                        continue
                    p_title = _clean_whitespace(title_el.text or "")
                    p_sum = _clean_whitespace(summary_el.text or "")
                    if len(p_sum) >= 100:
                        sections.append((p_title[:100], p_sum[:1500]))
                        if not first_url and id_el is not None and id_el.text:
                            first_url = id_el.text.strip()
                if not sections:
                    return None
                return HarvestedDocument(
                    url=first_url or f"https://arxiv.org/search/?query={urllib.parse.quote_plus(query)}",
                    title=f"Research on {query}",
                    source="arxiv",
                    topic=query,
                    summary=sections[0][1][:550],
                    sections=sections,
                )
        except Exception:
            return None
