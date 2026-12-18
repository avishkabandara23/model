"""Converts harvested internet documents into high-quality conversational training pairs."""

from __future__ import annotations

import re

from .web_harvester import HarvestedDocument

OVERVIEW_TEMPLATES = [
    "What is {title}?",
    "Can you explain {title} in clear terms?",
    "Tell me about {title}.",
    "Give me a concise overview of {title}.",
]

SECTION_TEMPLATES = [
    "Tell me about {section} in {title}.",
    "What should I know regarding {title} and {section}?",
    "Explain the {section} aspect of {title}.",
]


def is_clean_prose(text: str) -> bool:
    """Reject scraped nav menus, quote-heavy lists, tables, or broken fragments before GPU training."""
    s = text.strip()
    if len(s) < 90 or len(s) > 700:
        return False
    if s[-1] not in ".!?":
        return False
    if s.count('"') >= 5 or s.count("|") >= 3 or s.count("{") >= 2:
        return False
    alpha_spaces = sum(1 for ch in s if ch.isalpha() or ch.isspace())
    if alpha_spaces / len(s) < 0.74:
        return False
    words = s.split()
    if len(words) < 14:
        return False
    avg_wlen = sum(len(w) for w in words) / len(words)
    if not (3.2 <= avg_wlen <= 9.5):
        return False
    return True


def split_into_bounded_chunks(text: str, min_chars: int = 90, max_chars: int = 620) -> list[str]:
    """Split text along sentence boundaries and retain only natural prose chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            if len(para) >= min_chars and is_clean_prose(para):
                chunks.append(para)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        current: list[str] = []
        current_len = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if current_len + len(s) + 1 <= max_chars:
                current.append(s)
                current_len += len(s) + 1
            else:
                if current:
                    joined = " ".join(current)
                    if is_clean_prose(joined):
                        chunks.append(joined)
                current = [s[:max_chars]]
                current_len = len(current[0])

        if current:
            joined = " ".join(current)
            if is_clean_prose(joined):
                chunks.append(joined)

    return chunks


def build_conversational_samples(doc: HarvestedDocument) -> list[tuple[str, str]]:
    """Create clean conversational (user_prompt, assistant_reply) pairs for continual LoRA training."""
    samples: list[tuple[str, str]] = []
    clean_title = re.sub(r"\s*\(Web Summary\)\s*$", "", doc.title).strip()
    if not clean_title:
        clean_title = doc.topic

    for sec_idx, (section_name, body) in enumerate(doc.sections):
        chunks = split_into_bounded_chunks(body, min_chars=90, max_chars=620)
        if not chunks:
            continue

        is_overview = sec_idx == 0 or section_name.lower() in {"overview", "summary", "article"}
        if is_overview:
            for c_idx, chunk in enumerate(chunks[:2]):
                tmpl = OVERVIEW_TEMPLATES[(sec_idx + c_idx) % len(OVERVIEW_TEMPLATES)]
                prompt = tmpl.format(title=clean_title)
                samples.append((prompt, chunk))
        else:
            for c_idx, chunk in enumerate(chunks[:2]):
                tmpl = SECTION_TEMPLATES[(sec_idx + c_idx) % len(SECTION_TEMPLATES)]
                prompt = tmpl.format(title=clean_title, section=section_name)
                samples.append((prompt, chunk))

        if len(samples) >= 8:
            break

    return samples
