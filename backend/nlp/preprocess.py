"""Shared NLP preprocessing pipeline (runs spaCy once per request)."""

from dataclasses import dataclass
from functools import lru_cache
import re
import spacy
from spacy.tokens import Doc, Span, Token


@lru_cache(maxsize=1)
def get_nlp():
    """Load spaCy English model once and cache it."""
    return spacy.load("en_core_web_sm")


@dataclass
class PreprocessedEssay:
    raw_text: str
    cleaned_text: str
    paragraphs: list[str]
    doc: Doc
    sentences: list[Span]
    word_tokens: list[Token]
    content_tokens: list[Token]


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks (handles both blank-line and single-newline paragraphs)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    blocks = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    blocks = [b for b in blocks if b]
    # If pasted from Word/web with single '\n' between paragraphs, split when lines look like full paragraphs
    if len(blocks) == 1 and "\n" in blocks[0]:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in blocks[0].split("\n") if ln.strip()]
        if len(lines) >= 2 and (sum(len(ln) for ln in lines) / len(lines)) >= 80:
            blocks = lines
    return "\n\n".join(blocks)


def preprocess_text(text: str) -> PreprocessedEssay:
    """Run cleaning, paragraph splitting, tokenization, sentence segmentation, POS, lemma, dep."""
    cleaned = clean_text(text)
    paragraphs = [p for p in cleaned.split("\n\n") if p.strip()]
    nlp = get_nlp()
    doc = nlp(cleaned)
    sentences = [s for s in doc.sents if s.text.strip()]
    word_tokens = [t for t in doc if t.is_alpha]
    content_tokens = [t for t in word_tokens if not t.is_stop and len(t.text) > 1]
    return PreprocessedEssay(
        raw_text=text,
        cleaned_text=cleaned,
        paragraphs=paragraphs,
        doc=doc,
        sentences=sentences,
        word_tokens=word_tokens,
        content_tokens=content_tokens,
    )
