"""Module 1: Lexical Resource Analysis for IELTS Writing essays."""

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from backend.nlp.preprocess import PreprocessedEssay
from backend.schemas import LexicalResult, NgramItem, RepeatedWordItem

_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "awl.json"
_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
_CONNECTIVE_PREPS = {"of", "in", "on", "to", "for"}

_FALLBACK_SYNONYMS: dict[str, list[str]] = {
    "important": ["crucial", "significant", "vital", "essential", "pivotal"],
    "people": ["individuals", "citizens", "society", "residents", "the public"],
    "problem": ["issue", "challenge", "difficulty", "concern", "dilemma"],
    "good": ["beneficial", "advantageous", "positive", "effective", "favorable"],
    "bad": ["harmful", "detrimental", "adverse", "negative", "unfavorable"],
    "big": ["substantial", "considerable", "major", "significant", "massive"],
    "small": ["minor", "modest", "minimal", "limited", "slight"],
    "make": ["create", "generate", "produce", "establish", "form"],
    "use": ["utilize", "employ", "apply", "adopt", "leverage"],
    "think": ["believe", "argue", "contend", "maintain", "consider"],
    "show": ["demonstrate", "illustrate", "reveal", "indicate", "highlight"],
    "help": ["assist", "support", "facilitate", "enable", "aid"],
    "get": ["obtain", "acquire", "gain", "achieve", "receive"],
    "give": ["provide", "offer", "supply", "grant", "deliver"],
    "increase": ["rise", "grow", "surge", "expand", "escalate"],
    "decrease": ["decline", "drop", "fall", "diminish", "reduce"],
    "change": ["alter", "transform", "shift", "modify", "adjust"],
    "effect": ["impact", "consequence", "outcome", "influence", "result"],
    "cause": ["lead to", "trigger", "result in", "generate", "prompt"],
    "solution": ["measure", "remedy", "approach", "strategy", "resolution"],
    "way": ["method", "approach", "means", "manner", "strategy"],
    "thing": ["aspect", "factor", "element", "matter", "feature"],
    "society": ["community", "population", "the public", "civilization"],
    "government": ["authorities", "policymakers", "state", "administration"],
    "education": ["schooling", "academic training", "learning", "instruction"],
    "student": ["learner", "pupil", "scholar", "undergraduate"],
    "work": ["employment", "occupation", "labor", "profession"],
    "child": ["youngster", "youth", "minor", "juvenile"],
    "many": ["numerous", "several", "various", "a wide range of"],
    "very": ["extremely", "highly", "remarkably", "considerably"],
    "need": ["require", "demand", "necessitate"],
    "want": ["desire", "seek", "aspire to", "wish"],
    "say": ["state", "assert", "claim", "argue", "express"],
    "become": ["turn into", "grow", "develop into", "emerge as"],
    "improve": ["enhance", "strengthen", "elevate", "upgrade", "refine"],
    "develop": ["cultivate", "foster", "advance", "expand", "progress"],
    "reduce": ["curb", "mitigate", "alleviate", "lower", "minimize"],
    "create": ["establish", "generate", "produce", "design", "develop"],
    "provide": ["supply", "offer", "furnish", "deliver", "equip"],
    "affect": ["influence", "impact", "shape", "alter"],
}


@lru_cache(maxsize=1)
def load_awl() -> frozenset[str]:
    """Load and cache the Coxhead Academic Word List headwords."""
    with _DATA_PATH.open("r", encoding="utf-8") as f:
        words = json.load(f)
    return frozenset(w.strip().lower() for w in words if w.strip())


def _mtld_pass(tokens: list[str], threshold: float = 0.72) -> float:
    """Single directional pass of McCarthy & Jarvis (2010) MTLD."""
    if not tokens:
        return 0.0
    factors = 0.0
    types: set[str] = set()
    token_count = 0

    for tok in tokens:
        types.add(tok)
        token_count += 1
        if len(types) / token_count <= threshold:
            factors += 1.0
            types.clear()
            token_count = 0

    if token_count > 0:
        current_ttr = len(types) / token_count
        if current_ttr < 1.0:
            factors += (1.0 - current_ttr) / (1.0 - threshold)

    if factors == 0.0:
        return float(len(tokens))
    return len(tokens) / factors


def compute_mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Bidirectional MTLD score (average of forward and backward passes)."""
    if not tokens:
        return 0.0
    forward = _mtld_pass(tokens, threshold)
    backward = _mtld_pass(tokens[::-1], threshold)
    return round((forward + backward) / 2.0, 2)


def compute_mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio (Covington & McFall 2010), robust to essay length."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return round(len(set(tokens)) / n, 4)
    counts = Counter(tokens[:window])
    ttr_sum = len(counts) / window
    for i in range(window, n):
        out_tok = tokens[i - window]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
        counts[tokens[i]] += 1
        ttr_sum += len(counts) / window
    return round(ttr_sum / (n - window + 1), 4)


def compute_hdd(tokens: list[str], sample_size: int = 42) -> float:
    """Hypergeometric Distribution D (McCarthy & Jarvis 2007), length-invariant lexical diversity."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n < sample_size:
        return round(len(set(tokens)) / n, 4)
    total_comb = math.comb(n, sample_size)
    freq = Counter(tokens)
    expected_types = 0.0
    for count in freq.values():
        non_occ = n - count
        prob_zero = math.comb(non_occ, sample_size) / total_comb if non_occ >= sample_size else 0.0
        expected_types += 1.0 - prob_zero
    return round(expected_types / sample_size, 4)


def _get_synonyms(lemma: str, pos: str, limit: int = 5) -> list[str]:
    """Return POS-aware synonym suggestions via WordNet with curated fallback."""
    suggestions: list[str] = []
    seen = {lemma.lower()}

    try:
        from nltk.corpus import wordnet as wn

        pos_map = {
            "NOUN": wn.NOUN,
            "VERB": wn.VERB,
            "ADJ": wn.ADJ,
            "ADV": wn.ADV,
        }
        wn_pos = pos_map.get(pos)
        if wn_pos is not None:
            for syn in wn.synsets(lemma, pos=wn_pos):
                for l in syn.lemmas():
                    candidate = l.name().replace("_", " ").lower()
                    if candidate not in seen and candidate.replace(" ", "").isalpha():
                        seen.add(candidate)
                        suggestions.append(candidate)
                        if len(suggestions) >= limit:
                            break
                if len(suggestions) >= limit:
                    break
    except Exception:
        # shortcut: WordNet corpus may be missing before setup download, falls back to curated dict
        pass

    for fallback in _FALLBACK_SYNONYMS.get(lemma.lower(), []):
        if fallback.lower() not in seen:
            seen.add(fallback.lower())
            suggestions.append(fallback)
        if len(suggestions) >= limit:
            break

    return suggestions[:limit]


def _extract_collocations(essay: PreprocessedEssay, top_k: int = 10) -> list[NgramItem]:
    """Extract meaningful bigram and trigram collocations using POS patterns."""
    counts: Counter[str] = Counter()
    bigram_patterns = {
        ("ADJ", "NOUN"),
        ("NOUN", "NOUN"),
        ("VERB", "NOUN"),
        ("ADV", "ADJ"),
        ("ADV", "VERB"),
        ("VERB", "ADV"),
    }
    trigram_patterns = {
        ("ADJ", "NOUN", "NOUN"),
        ("VERB", "ADJ", "NOUN"),
        ("ADV", "ADJ", "NOUN"),
    }

    for sent in essay.sentences:
        tokens = [t for t in sent if t.is_alpha or t.is_punct]
        n = len(tokens)
        for i in range(n - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            if not (t1.is_alpha and t2.is_alpha):
                continue
            if (t1.pos_, t2.pos_) in bigram_patterns:
                if t1.is_stop and t2.is_stop:
                    continue
                if len(t1.text) < 2 or len(t2.text) < 2:
                    continue
                phrase = f"{t1.text.lower()} {t2.text.lower()}"
                counts[phrase] += 1

        for i in range(n - 2):
            t1, t2, t3 = tokens[i], tokens[i + 1], tokens[i + 2]
            if not (t1.is_alpha and t2.is_alpha and t3.is_alpha):
                continue
            pat = (t1.pos_, t2.pos_, t3.pos_)
            is_prep_trigram = (
                t1.pos_ == "NOUN"
                and t2.pos_ == "ADP"
                and t2.text.lower() in _CONNECTIVE_PREPS
                and t3.pos_ == "NOUN"
                and not t1.is_stop
                and not t3.is_stop
            )
            if pat in trigram_patterns or is_prep_trigram:
                phrase = f"{t1.text.lower()} {t2.text.lower()} {t3.text.lower()}"
                counts[phrase] += 1

    return [
        NgramItem(phrase=phrase, count=count)
        for phrase, count in counts.most_common(top_k)
    ]


def _extract_tfidf_keywords(essay: PreprocessedEssay, top_k: int = 10) -> list[str]:
    """Extract top representative terms via TF-IDF across paragraphs or sentences."""
    if len(essay.paragraphs) >= 2:
        docs = essay.paragraphs
    elif len(essay.sentences) >= 2:
        docs = [s.text for s in essay.sentences]
    else:
        counts = Counter(
            t.lemma_.lower()
            for t in essay.content_tokens
            if t.pos_ in _CONTENT_POS
        )
        return [word for word, _ in counts.most_common(top_k)]

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        )
        matrix = vectorizer.fit_transform(docs)
        scores = matrix.mean(axis=0).A1
        features = vectorizer.get_feature_names_out()
        ranked_indices = scores.argsort()[::-1][:top_k]
        return [str(features[i]) for i in ranked_indices if scores[i] > 0]
    except ValueError:
        return []


def _build_feedback(
    word_count: int,
    academic_ratio: float,
    mtld: float,
    repeated_words: list[RepeatedWordItem],
) -> list[str]:
    """Generate 2-4 concise, actionable feedback items based on lexical metrics."""
    if word_count == 0:
        return [
            "No valid words detected. Please submit a complete essay for lexical analysis.",
            "Aim for at least 150 words (Task 1) or 250 words (Task 2).",
        ]

    feedback: list[str] = []

    if academic_ratio >= 0.08:
        feedback.append(
            f"Strong academic vocabulary usage ({academic_ratio:.1%} of tokens from the AWL)."
        )
    elif academic_ratio >= 0.04:
        feedback.append(
            f"Moderate academic vocabulary ({academic_ratio:.1%} AWL). Replace common verbs/adjectives with precise academic alternatives to boost your score."
        )
    else:
        feedback.append(
            f"Low academic vocabulary ({academic_ratio:.1%} AWL). Incorporate more Academic Word List terms (e.g., 'significant', 'demonstrate', 'implement')."
        )

    if mtld >= 75:
        feedback.append(
            f"High lexical diversity (MTLD: {mtld:.1f}), showing a varied range of vocabulary."
        )
    elif mtld >= 50:
        feedback.append(
            f"Adequate lexical diversity (MTLD: {mtld:.1f}). Try varying phrasing across paragraphs to reach Band 7+."
        )
    else:
        feedback.append(
            f"Limited lexical diversity (MTLD: {mtld:.1f}). Avoid recycling the same words and introduce synonyms or paraphrasing."
        )

    if repeated_words:
        top_repeated = ", ".join(f"'{item.word}' ({item.count}x)" for item in repeated_words[:3])
        feedback.append(
            f"Frequently repeated content words: {top_repeated}. Use the suggested synonyms to reduce repetition."
        )
    else:
        feedback.append(
            "Good repetition control — no content words were heavily overused."
        )

    return feedback


def analyze_lexical(essay: PreprocessedEssay) -> LexicalResult:
    """Run lexical resource analysis on a preprocessed essay."""
    awl = load_awl()
    word_tokens = essay.word_tokens
    word_count = len(word_tokens)
    lemmas = [t.lemma_.lower() for t in word_tokens]
    unique_words = len(set(lemmas))

    if word_count == 0:
        return LexicalResult(
            word_count=0,
            unique_words=0,
            academic_word_count=0,
            academic_word_ratio=0.0,
            academic_words_found=[],
            ttr=0.0,
            mtld=0.0,
            vocabulary_diversity=0.0,
            advanced_word_count=0,
            advanced_words_found=[],
            repeated_words=[],
            top_collocations=[],
            tfidf_keywords=[],
            feedback=_build_feedback(0, 0.0, 0.0, []),
        )

    academic_tokens = [l for l in lemmas if l in awl]
    academic_word_count = len(academic_tokens)
    academic_words_found = sorted(set(academic_tokens))
    academic_word_ratio = round(academic_word_count / word_count, 4)

    ttr = round(unique_words / word_count, 4)
    mtld = compute_mtld(lemmas, threshold=0.72)
    mattr = compute_mattr(lemmas, window=50)
    hdd = compute_hdd(lemmas, sample_size=42)
    mtld_norm = min(mtld / 100.0, 1.0)
    vocabulary_diversity = round(min(max(0.5 * mtld_norm + 0.3 * mattr + 0.2 * hdd, 0.0), 1.0), 4)

    advanced_tokens = [
        t.lemma_.lower()
        for t in essay.content_tokens
        if t.lemma_.lower() in awl or (t.pos_ in _CONTENT_POS and len(t.lemma_) >= 8)
    ]
    advanced_word_count = len(advanced_tokens)
    advanced_words_found = sorted(set(advanced_tokens))

    # Track repeated content words with their most frequent POS tag.
    lemma_pos_counts: dict[str, Counter[str]] = {}
    lemma_counts: Counter[str] = Counter()
    for t in essay.content_tokens:
        if t.pos_ not in _CONTENT_POS:
            continue
        lem = t.lemma_.lower()
        if len(lem) <= 1:
            continue
        lemma_counts[lem] += 1
        lemma_pos_counts.setdefault(lem, Counter())[t.pos_] += 1

    repeated_words: list[RepeatedWordItem] = []
    for lem, count in lemma_counts.most_common():
        if count < 3:
            break
        top_pos = lemma_pos_counts[lem].most_common(1)[0][0]
        repeated_words.append(
            RepeatedWordItem(
                word=lem,
                pos=top_pos,
                count=count,
                suggestions=_get_synonyms(lem, top_pos),
            )
        )
        if len(repeated_words) >= 10:
            break

    top_collocations = _extract_collocations(essay, top_k=10)
    tfidf_keywords = _extract_tfidf_keywords(essay, top_k=10)
    feedback = _build_feedback(word_count, academic_word_ratio, mtld, repeated_words)

    return LexicalResult(
        word_count=word_count,
        unique_words=unique_words,
        academic_word_count=academic_word_count,
        academic_word_ratio=academic_word_ratio,
        academic_words_found=academic_words_found,
        ttr=ttr,
        mtld=mtld,
        mattr=mattr,
        hdd=hdd,
        vocabulary_diversity=vocabulary_diversity,
        advanced_word_count=advanced_word_count,
        advanced_words_found=advanced_words_found,
        repeated_words=repeated_words,
        top_collocations=top_collocations,
        tfidf_keywords=tfidf_keywords,
        feedback=feedback,
    )
