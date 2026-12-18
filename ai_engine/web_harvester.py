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

    def harvest_topic(self, topic_or_url: str) -> list[HarvestedDocument]:
        """Alias for `harvest()` used by agentic tool calls."""
        return self.harvest(topic_or_url)

    def harvest_fast(
        self, topic_or_url: str, max_sources: int = 3, timeout_sec: float = 5.0
    ) -> list[HarvestedDocument]:
        """Fast multi-source lookup when a user task or chat query hits an unknown topic."""
        query = topic_or_url.strip()
        if not query:
            return []

        if query.startswith(("http://", "https://")):
            doc = self.fetch_url(query, topic=query)
            return [doc] if doc else []

        results: list[HarvestedDocument] = []

        # 1. Wikipedia (with automatic keyword simplification fallback if long phrase has 0 hits)
        wiki_docs = self._harvest_wikipedia(query, max_articles=1, timeout_sec=timeout_sec)
        results.extend(wiki_docs)

        # 2. DuckDuckGo Instant Answer
        if len(results) < max_sources:
            ddg_doc = self._harvest_duckduckgo_instant(query, timeout_sec=timeout_sec)
            if ddg_doc:
                results.append(ddg_doc)

        # 3. Technical / Programming / Library queries -> StackOverflow + GitHub public APIs
        if len(results) < max_sources:
            so_doc = self._harvest_stackoverflow(query, timeout_sec=timeout_sec)
            if so_doc:
                results.append(so_doc)

        if len(results) < max_sources:
            gh_doc = self._harvest_github_topic(query, timeout_sec=timeout_sec)
            if gh_doc:
                results.append(gh_doc)

        # 4. ArXiv or Open Web Article fallback if still < 2 sources
        if len(results) < 2:
            arxiv_doc = self._harvest_arxiv(query, timeout_sec=timeout_sec)
            if arxiv_doc:
                results.append(arxiv_doc)

        if len(results) == 0:
            web_doc = self._harvest_public_web_article(query, timeout_sec=timeout_sec)
            if web_doc:
                results.append(web_doc)

        return results[:max_sources]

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

        # 3. StackOverflow & GitHub public REST APIs for technical/software topics
        if len(results) < 2:
            so_doc = self._harvest_stackoverflow(query)
            if so_doc:
                results.append(so_doc)
        if len(results) < 2:
            gh_doc = self._harvest_github_topic(query)
            if gh_doc:
                results.append(gh_doc)

        # 4. Open Web Article via Hacker News Algolia search (reads real public articles)
        web_doc = self._harvest_public_web_article(query)
        if web_doc:
            results.append(web_doc)

        # 5. ArXiv research summary for science/tech/math queries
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
                if not hits:
                    # Fallback: simplify multi-word task phrase to top 2-3 core keywords
                    kw = [
                        w
                        for w in re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]{2,}", query)
                        if w.lower()
                        not in {
                            "how", "what", "why", "explain", "guide", "tutorial", "overview",
                            "summary", "example", "examples", "using", "with", "about", "build",
                            "create", "write", "implement", "best", "practices", "details",
                        }
                    ]
                    if 1 <= len(kw) < len(query.split()):
                        short_q = " ".join(kw[:3])
                        retry_resp = client.get(
                            api_url,
                            params={
                                "action": "query",
                                "list": "search",
                                "srsearch": short_q,
                                "srlimit": max_articles,
                                "format": "json",
                            },
                        )
                        if retry_resp.status_code == 200:
                            hits = retry_resp.json().get("query", {}).get("search", [])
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

    def _harvest_duckduckgo_instant(
        self, query: str, timeout_sec: float | None = None
    ) -> HarvestedDocument | None:
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        try:
            with httpx.Client(
                headers=self._headers, timeout=req_timeout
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

    def _harvest_public_web_article(
        self, query: str, timeout_sec: float | None = None
    ) -> HarvestedDocument | None:
        """Find a high-signal public web article via HN Algolia open index and read it politely."""
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        try:
            with httpx.Client(
                headers=self._headers, timeout=req_timeout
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

    def _harvest_arxiv(
        self, query: str, timeout_sec: float | None = None
    ) -> HarvestedDocument | None:
        """Fetch open-access scientific paper abstracts from ArXiv API."""
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        try:
            with httpx.Client(
                headers=self._headers, timeout=req_timeout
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

    def _harvest_stackoverflow(
        self, query: str, timeout_sec: float | None = None
    ) -> HarvestedDocument | None:
        """Search StackOverflow's official unauthenticated REST API for technical/programming knowledge."""
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        try:
            with httpx.Client(headers=self._headers, timeout=req_timeout) as client:
                resp = client.get(
                    "https://api.stackexchange.com/2.3/search/excerpts",
                    params={
                        "order": "desc",
                        "sort": "relevance",
                        "q": query,
                        "site": "stackoverflow",
                        "pagesize": 4,
                    },
                )
                if resp.status_code != 200:
                    return None
                items = resp.json().get("items", [])
                sections: list[tuple[str, str]] = []
                first_qid: int | None = None
                for item in items:
                    title = _clean_whitespace(
                        BeautifulSoup(item.get("title") or "", "html.parser").get_text(" ")
                    )
                    excerpt = _clean_whitespace(
                        BeautifulSoup(item.get("excerpt") or item.get("body") or "", "html.parser").get_text(" ")
                    )
                    qid = item.get("question_id")
                    if len(excerpt) >= 60:
                        heading = title[:95] if title else "Technical Solution"
                        sections.append((heading, excerpt[:1600]))
                        if first_qid is None and qid:
                            first_qid = int(qid)
                if not sections:
                    return None
                url = (
                    f"https://stackoverflow.com/questions/{first_qid}"
                    if first_qid
                    else f"https://stackoverflow.com/search?q={urllib.parse.quote_plus(query)}"
                )
                return HarvestedDocument(
                    url=url,
                    title=f"StackOverflow Technical Reference: {query[:70]}",
                    source="stackoverflow",
                    topic=query,
                    summary=sections[0][1][:550],
                    sections=sections[:4],
                )
        except Exception:
            return None

    def _harvest_github_topic(
        self, query: str, timeout_sec: float | None = None
    ) -> HarvestedDocument | None:
        """Search GitHub's official public REST API for libraries, tools, protocols, and SDKs."""
        req_timeout = timeout_sec if timeout_sec is not None else self.config.http_timeout_sec
        gh_headers = {**self._headers, "Accept": "application/vnd.github+json"}
        try:
            with httpx.Client(headers=gh_headers, timeout=req_timeout) as client:
                resp = client.get(
                    "https://api.github.com/search/repositories",
                    params={"q": query, "sort": "stars", "order": "desc", "per_page": 3},
                )
                if resp.status_code != 200:
                    return None
                repos = resp.json().get("items", [])
                if not repos:
                    return None
                sections: list[tuple[str, str]] = []
                primary_url = ""
                primary_name = ""
                for repo in repos[:3]:
                    full_name = repo.get("full_name") or ""
                    desc = _clean_whitespace(repo.get("description") or "")
                    html_url = repo.get("html_url") or ""
                    lang = repo.get("language") or "Multi-language"
                    stars = repo.get("stargazers_count", 0)
                    topics = ", ".join((repo.get("topics") or [])[:8])
                    if not full_name or len(desc) < 20:
                        continue
                    if not primary_url:
                        primary_url = html_url
                        primary_name = full_name
                    info = (
                        f"Repository: {full_name} ({lang}, {stars} stars)\n"
                        f"URL: {html_url}\n"
                        f"Description: {desc}"
                        + (f"\nTopics: {topics}" if topics else "")
                    )
                    sections.append((full_name[:90], info))

                # Also try fetching raw README excerpt of the top repository if allowed
                top_repo = repos[0]
                full_n = top_repo.get("full_name")
                default_branch = top_repo.get("default_branch") or "main"
                if full_n:
                    for readme_name in ("README.md", "readme.md"):
                        raw_url = f"https://raw.githubusercontent.com/{full_n}/{default_branch}/{readme_name}"
                        r_resp = client.get(raw_url, timeout=min(req_timeout, 3.5))
                        if r_resp.status_code == 200 and len(r_resp.text) >= 120:
                            clean_md = _clean_whitespace(r_resp.text[:3000])
                            sections.append((f"{full_n} README Overview", clean_md[:2000]))
                            break

                if not sections:
                    return None
                return HarvestedDocument(
                    url=primary_url or f"https://github.com/search?q={urllib.parse.quote_plus(query)}",
                    title=f"GitHub Open-Source Reference: {primary_name or query[:60]}",
                    source="github",
                    topic=query,
                    summary=sections[0][1][:550],
                    sections=sections[:4],
                )
        except Exception:
            return None
