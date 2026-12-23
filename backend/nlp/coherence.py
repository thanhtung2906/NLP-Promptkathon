"""Module 4: Coherence and Cohesion analysis using 4 NLP feature groups:
1. Paragraph Structure (20%)
2. Linking Words Usage (20%)
3. Sentence Semantic Similarity via Sentence-BERT / TF-IDF (30%)
4. Logical Flow: temporal progression, comparison/contrast, topic development (30%)
"""

from functools import lru_cache
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..schemas import CoherenceAlert, CoherenceResult, SentencePairSimilarity
from .preprocess import PreprocessedEssay

LINKING_WORDS: dict[str, list[str]] = {
    "addition": [
        "furthermore",
        "moreover",
        "in addition",
        "additionally",
        "besides",
        "notably",
        "in particular",
        "specifically",
        "also",
    ],
    "contrast": [
        "however",
        "nevertheless",
        "nonetheless",
        "on the other hand",
        "although",
        "even though",
        "whereas",
        "in contrast",
        "by contrast",
        "conversely",
        "while",
        "despite",
        "in spite of",
        "instead",
        "yet",
    ],
    "comparison": [
        "similarly",
        "likewise",
        "meanwhile",
        "in comparison",
        "compared with",
        "compared to",
        "as opposed to",
        "equally",
    ],
    "cause_effect": [
        "therefore",
        "consequently",
        "thus",
        "as a result",
        "because",
        "hence",
        "due to",
        "owing to",
        "so that",
        "leading to",
    ],
    "example": ["for example", "for instance", "such as", "namely"],
    "sequence_conclusion": [
        "firstly",
        "secondly",
        "thirdly",
        "finally",
        "initially",
        "subsequently",
        "thereafter",
        "afterwards",
        "eventually",
        "in conclusion",
        "to sum up",
        "to summarize",
        "in summary",
        "overall",
    ],
}

_LINKING_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    cat: [(phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)) for phrase in phrases]
    for cat, phrases in LINKING_WORDS.items()
}

_OVERVIEW_RE = re.compile(
    r"\b(overall|in general|generally|it is clear that|as can be seen|in summary|taken together)\b",
    re.IGNORECASE,
)
_CONCLUSION_RE = re.compile(
    r"\b(in conclusion|to conclude|to sum up|to summarize|in summary|all in all)\b",
    re.IGNORECASE,
)
_TEMPORAL_RE = re.compile(
    r"\b((?:19|20)\d{2}|initially|subsequently|thereafter|afterwards|meanwhile|eventually|"
    r"over the period|between \d{4} and \d{4}|from \d{4} to \d{4}|by \d{4}|during the|decades?)\b",
    re.IGNORECASE,
)
_COMPARISON_REL_RE = re.compile(
    r"\b(by contrast|in contrast|conversely|whereas|while|compared (?:with|to)|higher than|"
    r"lower than|more than|less than|opposite|similarly|likewise|outweigh|most popular|highest|lowest)\b",
    re.IGNORECASE,
)

REPETITION_THRESHOLD = 0.88
TOPIC_SHIFT_THRESHOLD = 0.15


@lru_cache(maxsize=1)
def _load_sbert_model():
    """Load Sentence-BERT model lazily on CPU and cache it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def _encode_tfidf(texts: list[str]) -> np.ndarray:
    """Encode texts into L2-normalized TF-IDF vectors."""
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        vectorizer = TfidfVectorizer(stop_words=None)
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return np.zeros((len(texts), 1), dtype=np.float32)
    return matrix.toarray().astype(np.float32)


def encode_texts(texts: list[str], method: str = "sbert") -> tuple[np.ndarray, str]:
    """Return L2-normalized embeddings and the actual method label used.

    Falls back to TF-IDF if Sentence-BERT cannot be loaded (e.g., offline environment).
    """
    if not texts:
        label = "sentence-bert (all-MiniLM-L6-v2)" if method == "sbert" else "tfidf"
        return np.empty((0, 0), dtype=np.float32), label

    if method == "sbert":
        try:
            model = _load_sbert_model()
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype=np.float32), "sentence-bert (all-MiniLM-L6-v2)"
        except Exception:
            pass

    return _encode_tfidf(texts), "tfidf"


def _cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity for L2-normalized vectors, handling zero vectors."""
    if np.linalg.norm(vec_a) == 0 or np.linalg.norm(vec_b) == 0:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b), -1.0, 1.0))


def _detect_linking_words(text: str) -> tuple[int, dict[str, list[str]]]:
    """Count and categorize discourse markers in the essay."""
    found: dict[str, list[str]] = {}
    total = 0
    for category, patterns in _LINKING_PATTERNS.items():
        matches: list[str] = []
        for phrase, regex in patterns:
            count = len(regex.findall(text))
            if count:
                matches.extend([phrase] * count)
        found[category] = matches
        total += len(matches)
    return total, found


def _detect_paragraph_roles(paragraphs: list[str]) -> list[str]:
    """Classify each paragraph as introduction, overview, body, or conclusion."""
    n = len(paragraphs)
    if n == 0:
        return []
    if n == 1:
        return ["body"]

    roles: list[str] = []
    for idx, para in enumerate(paragraphs):
        if idx == 0:
            roles.append("introduction")
        elif idx == 1 and _OVERVIEW_RE.search(para) and n >= 3:
            roles.append("overview")
        elif idx == n - 1 and _CONCLUSION_RE.search(para):
            roles.append("conclusion")
        elif idx == n - 1 and _OVERVIEW_RE.search(para) and "overview" not in roles:
            roles.append("overview")
        else:
            roles.append("body")
    return roles


def _sentence_paragraph_indices(essay: PreprocessedEssay, sent_texts: list[str]) -> list[int]:
    """Map each sentence to its paragraph index using character offsets."""
    if not essay.paragraphs:
        return [0] * len(sent_texts)

    para_spans: list[tuple[int, int]] = []
    cursor = 0
    for para in essay.paragraphs:
        pos = essay.cleaned_text.find(para, cursor)
        if pos == -1:
            pos = cursor
        para_spans.append((pos, pos + len(para)))
        cursor = pos + len(para)

    sent_para_idx: list[int] = []
    for sent in essay.sentences:
        if not sent.text.strip():
            continue
        assigned = 0
        for p_idx, (p_start, p_end) in enumerate(para_spans):
            if p_start <= sent.start_char <= p_end:
                assigned = p_idx
                break
        sent_para_idx.append(assigned)
    return sent_para_idx


def _score_semantic_band(sim: float) -> float:
    """Optimal semantic similarity sits in a healthy middle band (neither repetitive nor disjoint)."""
    if 0.28 <= sim <= 0.78:
        return 1.0
    if sim < 0.28:
        return max(0.0, min(1.0, (sim - 0.05) / 0.23))
    return max(0.0, min(1.0, (1.0 - sim) / 0.22))


def analyze_coherence(
    essay: PreprocessedEssay,
    embedding_method: str = "sbert",
) -> CoherenceResult:
    """Analyze paragraph structure, linking words, semantic similarity, and logical flow."""
    paragraph_count = len(essay.paragraphs)
    paragraph_roles = _detect_paragraph_roles(essay.paragraphs)
    linking_word_count, linking_words_by_category = _detect_linking_words(essay.cleaned_text)

    sent_texts = [s.text.strip() for s in essay.sentences if s.text.strip()]
    sent_para_idx = _sentence_paragraph_indices(essay, sent_texts)

    # Encode sentences and paragraphs in a single batched call
    combined = sent_texts + essay.paragraphs
    all_embs, used_method = encode_texts(combined, method=embedding_method)
    sent_embs = all_embs[: len(sent_texts)]
    para_embs = all_embs[len(sent_texts) :]

    adjacent_similarities: list[SentencePairSimilarity] = []
    intra_sims: list[float] = []
    sent_to_para_sims: list[float] = []
    alerts: list[CoherenceAlert] = []

    for i in range(len(sent_texts)):
        p_idx = sent_para_idx[i] if i < len(sent_para_idx) else 0
        if p_idx < len(para_embs):
            sent_to_para_sims.append(_cosine_sim(sent_embs[i], para_embs[p_idx]))

    for i in range(len(sent_texts) - 1):
        sim = round(_cosine_sim(sent_embs[i], sent_embs[i + 1]), 4)
        same_para = (
            i + 1 < len(sent_para_idx) and sent_para_idx[i] == sent_para_idx[i + 1]
        )
        adjacent_similarities.append(
            SentencePairSimilarity(sent_a_index=i, sent_b_index=i + 1, similarity=sim)
        )
        if same_para:
            intra_sims.append(sim)

        if sim >= REPETITION_THRESHOLD:
            alerts.append(
                CoherenceAlert(
                    alert_type="repetition",
                    sentence_indices=[i, i + 1],
                    message=(
                        f"Sentences {i + 1} and {i + 2} have very high semantic similarity "
                        f"({sim:.2f}), which may indicate repetition."
                    ),
                )
            )
        # Only flag topic_shift within the same paragraph (switching paragraphs naturally shifts subtopic)
        elif same_para and sim < TOPIC_SHIFT_THRESHOLD:
            alerts.append(
                CoherenceAlert(
                    alert_type="topic_shift",
                    sentence_indices=[i, i + 1],
                    message=(
                        f"Low semantic similarity ({sim:.2f}) between sentences {i + 1} and "
                        f"{i + 2} within the same paragraph; this is a supporting signal of a "
                        "possible abrupt shift, not automatic proof of poor coherence."
                    ),
                )
            )

    avg_adjacent_similarity = (
        round(sum(p.similarity for p in adjacent_similarities) / len(adjacent_similarities), 4)
        if adjacent_similarities
        else 0.0
    )
    intra_paragraph_similarity = (
        round(sum(intra_sims) / len(intra_sims), 4) if intra_sims else avg_adjacent_similarity
    )
    avg_sent_para_sim = (
        sum(sent_to_para_sims) / len(sent_to_para_sims) if sent_to_para_sims else 0.0
    )

    if len(sent_texts) >= 5 and linking_word_count < len(sent_texts) / 5:
        alerts.append(
            CoherenceAlert(
                alert_type="low_linking",
                sentence_indices=[],
                message=(
                    f"Only {linking_word_count} linking word(s) detected across "
                    f"{len(sent_texts)} sentences. Consider adding cohesive devices where natural."
                ),
            )
        )

    if paragraph_count == 1 and len(essay.word_tokens) >= 120:
        alerts.append(
            CoherenceAlert(
                alert_type="short_paragraphs",
                sentence_indices=[],
                message=(
                    "The essay is written as a single paragraph despite having 120+ words. "
                    "Split it into clear introduction, body, and conclusion/overview paragraphs."
                ),
            )
        )

    # --- 4-Group Coherence Subscores (each 0.0 - 1.0) ---
    # 1. Paragraph Structure (20%)
    has_intro = "introduction" in paragraph_roles
    has_overview_or_concl = ("overview" in paragraph_roles) or ("conclusion" in paragraph_roles)
    body_count = paragraph_roles.count("body")
    para_count_s = min(1.0, max(0.0, (paragraph_count - 1) / 3.0))
    role_s = (
        (0.35 if has_intro else 0.0)
        + (0.35 if has_overview_or_concl else 0.0)
        + (0.30 if body_count >= 2 else (0.15 if body_count == 1 else 0.0))
    )
    paragraph_structure_s = round(0.5 * para_count_s + 0.5 * role_s, 4)

    # 2. Linking Words Usage (20%)
    active_categories = [cat for cat, items in linking_words_by_category.items() if items]
    cat_diversity_s = min(1.0, len(active_categories) / 3.0)
    link_density = linking_word_count / max(len(sent_texts), 1)
    density_s = min(1.0, link_density / 0.45)
    linking_words_s = round(0.55 * cat_diversity_s + 0.45 * density_s, 4)

    # 3. Sentence Semantic Similarity (30%) — intra-paragraph adjacent + sentence-to-paragraph topic
    adj_band_s = _score_semantic_band(intra_paragraph_similarity)
    topic_band_s = _score_semantic_band(avg_sent_para_sim) if sent_to_para_sims else adj_band_s
    semantic_similarity_s = round(0.55 * adj_band_s + 0.45 * topic_band_s, 4)

    # 4. Logical Flow (30%) — temporal progression + comparison/contrast + smooth development
    temporal_hits = len(_TEMPORAL_RE.findall(essay.cleaned_text))
    comparison_hits = len(_COMPARISON_REL_RE.findall(essay.cleaned_text))
    temporal_s = min(1.0, temporal_hits / 3.0)
    comparison_s = min(1.0, comparison_hits / 3.0)
    rep_count = sum(1 for a in alerts if a.alert_type == "repetition")
    progression_s = max(0.0, 1.0 - 0.25 * rep_count) * (0.5 + 0.5 * semantic_similarity_s)
    logical_flow_score = round(
        0.30 * temporal_s + 0.35 * comparison_s + 0.35 * progression_s, 4
    )

    coherence_subscores = {
        "paragraph_structure": paragraph_structure_s,
        "linking_words": linking_words_s,
        "semantic_similarity": semantic_similarity_s,
        "logical_flow": logical_flow_score,
    }

    feedback: list[str] = []
    if paragraph_count >= 4:
        roles_str = ", ".join(paragraph_roles)
        feedback.append(f"Well-structured into {paragraph_count} paragraphs ({roles_str}).")
    elif paragraph_count == 1 and len(essay.word_tokens) >= 120:
        feedback.append("Use multiple paragraphs to organize distinct main ideas clearly.")
    else:
        feedback.append(f"Essay contains {paragraph_count} paragraph(s).")

    if linking_word_count == 0:
        feedback.append(
            "No common linking words were detected. Use varied discourse markers to clarify relationships."
        )
    elif len(active_categories) >= 3:
        feedback.append(
            f"Good variety of linking words ({linking_word_count} total across "
            f"{len(active_categories)} categories)."
        )
    else:
        feedback.append(
            f"Detected {linking_word_count} linking word(s) across {len(active_categories)} "
            "category/categories; try diversifying transitions (e.g., contrast, comparison, sequence)."
        )

    if any(a.alert_type == "repetition" for a in alerts):
        feedback.append(
            "Some adjacent sentences appear highly repetitive; consider combining ideas or adding new detail."
        )
    if any(a.alert_type == "topic_shift" for a in alerts):
        feedback.append(
            "A few sentences within the same paragraph show low semantic similarity—review transitions to ensure smooth progression."
        )

    return CoherenceResult(
        paragraph_count=paragraph_count,
        paragraph_roles=paragraph_roles,
        linking_word_count=linking_word_count,
        linking_words_by_category=linking_words_by_category,
        avg_adjacent_similarity=avg_adjacent_similarity,
        intra_paragraph_similarity=intra_paragraph_similarity,
        logical_flow_score=logical_flow_score,
        coherence_subscores=coherence_subscores,
        adjacent_similarities=adjacent_similarities,
        alerts=alerts,
        embedding_method=used_method,
        feedback=feedback,
    )
