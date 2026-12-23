"""Module 5: Task Response analysis using prompt-essay similarity, keyword coverage, and structure signals."""

import re

from ..schemas import TaskResponseResult
from .coherence import _cosine_sim, encode_texts
from .preprocess import PreprocessedEssay, get_nlp

GENERIC_PROMPT_WORDS = {
    "essay",
    "discuss",
    "give",
    "opinion",
    "write",
    "word",
    "words",
    "reason",
    "reasons",
    "include",
    "example",
    "examples",
    "extent",
    "agree",
    "disagree",
    "summarize",
    "chart",
    "graph",
    "table",
}

THESIS_MARKERS = {
    "task2": [
        "i believe",
        "in my opinion",
        "this essay will",
        "i agree",
        "i disagree",
        "in conclusion",
        "it is argued",
    ],
    "task1": [
        "overall",
        "in general",
        "it is clear that",
        "as can be seen",
        "the chart illustrates",
    ],
}

SUPPORTING_MARKERS = [
    "for example",
    "for instance",
    "such as",
    "because",
    "since",
    "due to",
    "according to",
    "data",
    "percent",
    "%",
    "research",
    "study",
]


def _extract_prompt_keywords(prompt: str) -> list[str]:
    """Extract unique content lemmas from the prompt, excluding generic instructions."""
    doc = get_nlp()(prompt)
    keywords: list[str] = []
    seen: set[str] = set()
    for token in doc:
        if not token.is_alpha or token.is_stop:
            continue
        lemma = token.lemma_.lower()
        if len(lemma) <= 1 or lemma in GENERIC_PROMPT_WORDS or token.lower_ in GENERIC_PROMPT_WORDS:
            continue
        if lemma not in seen:
            seen.add(lemma)
            keywords.append(lemma)
    return keywords


def _has_any_marker(text: str, markers: list[str]) -> bool:
    """Case-insensitive check for phrases/markers using word boundaries for word markers."""
    lower = text.lower()
    for marker in markers:
        if marker == "%":
            if "%" in lower:
                return True
        elif re.search(rf"\b{re.escape(marker)}\b", lower):
            return True
    return False


def analyze_task_response(
    prompt: str,
    essay: PreprocessedEssay,
    task_type: str = "task2",
    embedding_method: str = "sbert",
) -> TaskResponseResult:
    """Evaluate how well the essay addresses the prompt, length target, and key structural signals."""
    texts = [prompt, essay.cleaned_text, *essay.paragraphs]
    embeddings, used_method = encode_texts(texts, method=embedding_method)

    prompt_emb = embeddings[0]
    essay_emb = embeddings[1]
    prompt_essay_similarity = round(_cosine_sim(prompt_emb, essay_emb), 4)
    paragraph_relevances = [
        round(_cosine_sim(prompt_emb, embeddings[2 + i]), 4)
        for i in range(len(essay.paragraphs))
    ]

    prompt_keywords = _extract_prompt_keywords(prompt)
    essay_lemmas = {t.lemma_.lower() for t in essay.word_tokens}
    covered_keywords = [kw for kw in prompt_keywords if kw in essay_lemmas]
    missing_keywords = [kw for kw in prompt_keywords if kw not in essay_lemmas]
    keyword_coverage_ratio = (
        round(len(covered_keywords) / len(prompt_keywords), 4) if prompt_keywords else 1.0
    )

    min_word_target = 150 if task_type == "task1" else 250
    word_count = len(essay.word_tokens)
    meets_word_count = word_count >= min_word_target

    markers = THESIS_MARKERS.get(task_type, THESIS_MARKERS["task2"])
    has_thesis_signal = _has_any_marker(essay.cleaned_text, markers)
    has_supporting_examples = _has_any_marker(essay.cleaned_text, SUPPORTING_MARKERS)

    off_topic_warning = prompt_essay_similarity < 0.30 and keyword_coverage_ratio < 0.35

    feedback: list[str] = []
    if off_topic_warning:
        feedback.append(
            "Warning: both semantic similarity and prompt keyword coverage are low; "
            "the essay may not directly address the prompt."
        )
    elif prompt_essay_similarity >= 0.5:
        feedback.append(
            "Strong semantic relevance to the prompt. Note that high similarity alone "
            "does not guarantee full task fulfillment—check that every part of the question is answered."
        )
    else:
        feedback.append(
            "Moderate semantic relevance to the prompt. Review the question to ensure all parts are covered; "
            "semantic similarity alone does not guarantee full task fulfillment."
        )

    if missing_keywords:
        shown = ", ".join(missing_keywords[:5])
        feedback.append(f"Consider addressing or paraphrasing these prompt concepts: {shown}.")

    if not meets_word_count:
        feedback.append(
            f"Word count ({word_count}) is below the {task_type.upper()} minimum target of {min_word_target} words."
        )
    else:
        feedback.append(f"Meets the {task_type.upper()} minimum word target ({word_count}/{min_word_target}).")

    if not has_thesis_signal:
        label = "overview statement" if task_type == "task1" else "clear thesis or position statement"
        feedback.append(f"No explicit {label} marker detected; state your main point clearly.")

    if not has_supporting_examples:
        feedback.append(
            "No common evidence or example markers detected; support key claims with specific examples or data."
        )

    return TaskResponseResult(
        prompt_essay_similarity=prompt_essay_similarity,
        keyword_coverage_ratio=keyword_coverage_ratio,
        prompt_keywords=prompt_keywords,
        covered_keywords=covered_keywords,
        missing_keywords=missing_keywords,
        min_word_target=min_word_target,
        meets_word_count=meets_word_count,
        has_thesis_signal=has_thesis_signal,
        has_supporting_examples=has_supporting_examples,
        paragraph_relevances=paragraph_relevances,
        off_topic_warning=off_topic_warning,
        embedding_method=used_method,
        feedback=feedback,
    )
