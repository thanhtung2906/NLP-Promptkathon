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


_TASK1_CHART_TYPES: list[tuple[str, str]] = [
    ("bar_chart", r"\bbar\s+charts?\b"),
    ("line_graph", r"\bline\s+graphs?\b"),
    ("pie_chart", r"\bpie\s+charts?\b"),
    ("table", r"\btables?\b"),
    ("map", r"\bmaps?\b"),
    ("process_diagram", r"\b(process|diagram|flow\s*chart|stages?)\b"),
    ("chart_general", r"\b(chart|graph)\b"),
]

_TASK1_TREND_RE = re.compile(
    r"\b(increase[ds]?|rose|risen|grew|growth|decline[ds]?|fell|dropped|peak(?:ed)?|"
    r"fluctuat(?:ed|ions?)|remain(?:ed)?\s+(?:stable|constant|the\s+most)|surged|upward|downward|trajectory)\b",
    re.IGNORECASE,
)
_TASK1_DATA_RE = re.compile(r"\b\d+(?:\.\d+)?%|\b\d{4}\b|\b(percent|percentage|threefold|twofold|double[ds]?|half|quarter)\b", re.IGNORECASE)
_TASK1_COMPARISON_RE = re.compile(
    r"\b(higher|lower|more\s+than|less\s+than|compared\s+(?:with|to)|whereas|while|by\s+contrast|conversely|highest|lowest|most\s+popular)\b",
    re.IGNORECASE,
)

_TASK2_PROMPT_TYPES: list[tuple[str, str]] = [
    ("advantages_disadvantages", r"\b(advantages?|disadvantages?|outweigh|drawbacks?|benefits?)\b"),
    ("discussion", r"\b(discuss\s+both|both\s+views|both\s+sides)\b"),
    ("problem_solution", r"\b(problems?|causes?|solutions?|measures?)\b"),
    ("opinion", r"\b(agree\s+or\s+disagree|to\s+what\s+extent|your\s+opinion)\b"),
]
_TASK2_CONCLUSION_RE = re.compile(r"\b(in\s+conclusion|to\s+conclude|to\s+sum\s+up|to\s+summarize)\b", re.IGNORECASE)


def _analyze_task1_signals(prompt: str, text: str) -> tuple[str, dict[str, bool]]:
    chart_type = "chart_general"
    for label, pat in _TASK1_CHART_TYPES:
        if re.search(pat, prompt, re.IGNORECASE):
            chart_type = label
            break
    signals = {
        "has_overview": _has_any_marker(text, THESIS_MARKERS["task1"]),
        "has_trend_language": bool(_TASK1_TREND_RE.search(text)),
        "has_data_figures": bool(_TASK1_DATA_RE.search(text)),
        "has_comparisons": bool(_TASK1_COMPARISON_RE.search(text)),
    }
    return chart_type, signals


def _analyze_task2_signals(prompt: str, text: str) -> tuple[str, dict[str, bool]]:
    prompt_type = "two_part_or_general"
    for label, pat in _TASK2_PROMPT_TYPES:
        if re.search(pat, prompt, re.IGNORECASE):
            prompt_type = label
            break
    signals = {
        "has_clear_position": _has_any_marker(text, THESIS_MARKERS["task2"]),
        "has_supporting_evidence": _has_any_marker(text, SUPPORTING_MARKERS),
        "has_conclusion": bool(_TASK2_CONCLUSION_RE.search(text)),
        "has_counterpoint_or_balance": bool(
            re.search(r"\b(however|although|nevertheless|on\s+the\s+other\s+hand|critics\s+argue|while)\b", text, re.IGNORECASE)
        ),
    }
    return prompt_type, signals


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

    if task_type == "task1":
        prompt_category, task_specific_signals = _analyze_task1_signals(prompt, essay.cleaned_text)
        has_thesis_signal = task_specific_signals["has_overview"]
        has_supporting_examples = (
            task_specific_signals["has_data_figures"] or _has_any_marker(essay.cleaned_text, SUPPORTING_MARKERS)
        )
    else:
        prompt_category, task_specific_signals = _analyze_task2_signals(prompt, essay.cleaned_text)
        has_thesis_signal = task_specific_signals["has_clear_position"]
        has_supporting_examples = task_specific_signals["has_supporting_evidence"]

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
        prompt_category=prompt_category,
        task_specific_signals=task_specific_signals,
        embedding_method=used_method,
        feedback=feedback,
    )
