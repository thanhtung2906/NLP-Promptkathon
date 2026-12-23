"""Unit tests for Module 4 (Coherence and Cohesion) and Module 5 (Task Response)."""

import pytest

from backend.nlp.coherence import analyze_coherence, encode_texts
from backend.nlp.preprocess import preprocess_text
from backend.nlp.task_response import analyze_task_response


def test_linking_words_categorization():
    text = (
        "Firstly, remote work offers flexibility. Moreover, it reduces commuting time. "
        "However, some employees feel isolated. Therefore, companies should provide balance. "
        "For example, hybrid schedules work well. In conclusion, flexibility matters."
    )
    essay = preprocess_text(text)
    result = analyze_coherence(essay, embedding_method="tfidf")

    assert result.embedding_method == "tfidf"
    assert result.linking_word_count >= 6
    assert "moreover" in result.linking_words_by_category["addition"]
    assert "however" in result.linking_words_by_category["contrast"]
    assert "therefore" in result.linking_words_by_category["cause_effect"]
    assert "for example" in result.linking_words_by_category["example"]
    assert "firstly" in result.linking_words_by_category["sequence_conclusion"]
    assert "in conclusion" in result.linking_words_by_category["sequence_conclusion"]


def test_repetition_alert():
    text = (
        "Education plays a vital role in modern society and economic growth. "
        "Education plays a vital role in modern society and economic growth. "
        "Technology continues to change classroom learning."
    )
    essay = preprocess_text(text)
    result = analyze_coherence(essay, embedding_method="tfidf")

    rep_alerts = [a for a in result.alerts if a.alert_type == "repetition"]
    assert len(rep_alerts) == 1
    assert rep_alerts[0].sentence_indices == [0, 1]


def test_topic_shift_alert():
    text = (
        "Renewable solar panels generate clean electricity for urban residential rooftops. "
        "Classical violinists practice Baroque concertos with disciplined bow technique."
    )
    essay = preprocess_text(text)
    result = analyze_coherence(essay, embedding_method="tfidf")

    shift_alerts = [a for a in result.alerts if a.alert_type == "topic_shift"]
    assert len(shift_alerts) == 1
    assert shift_alerts[0].sentence_indices == [0, 1]
    assert "supporting signal" in shift_alerts[0].message.lower()


def test_low_linking_and_short_paragraphs_alerts():
    single_para = " ".join(
        [
            "Students learn many subjects in school every year.",
            "Teachers assign homework regularly across different classes.",
            "Parents monitor academic grades during each semester.",
            "Libraries supply reference books for reading assignments.",
            "Exams measure comprehension at the end of term.",
            "Classrooms contain desks chairs boards and projectors.",
        ]
        * 3
    )
    essay = preprocess_text(single_para)
    assert len(essay.word_tokens) >= 120

    result = analyze_coherence(essay, embedding_method="tfidf")
    alert_types = {a.alert_type for a in result.alerts}
    assert "low_linking" in alert_types
    assert "short_paragraphs" in alert_types


def test_task_response_on_topic_vs_off_topic():
    prompt = (
        "Some people think governments should invest more in public transport than in roads. "
        "To what extent do you agree or disagree? Give reasons and include relevant examples."
    )
    on_topic_text = (
        "In my opinion, governments should invest more in public transport than in roads.\n\n"
        "For example, reliable public transport reduces traffic congestion and carbon emissions. "
        "Research shows that cities investing in metro systems see higher mobility."
    )
    off_topic_text = (
        "Baking sourdough bread requires patience, starter culture, and warm fermentation.\n\n"
        "A crisp golden crust depends on oven steam and proper dough hydration."
    )

    on_res = analyze_task_response(
        prompt, preprocess_text(on_topic_text), task_type="task2", embedding_method="tfidf"
    )
    off_res = analyze_task_response(
        prompt, preprocess_text(off_topic_text), task_type="task2", embedding_method="tfidf"
    )

    assert on_res.prompt_essay_similarity > off_res.prompt_essay_similarity
    assert on_res.keyword_coverage_ratio > off_res.keyword_coverage_ratio
    assert on_res.off_topic_warning is False
    assert off_res.off_topic_warning is True
    assert on_res.has_thesis_signal is True
    assert on_res.has_supporting_examples is True
    assert len(on_res.paragraph_relevances) == 2


def test_task1_vs_task2_word_targets_and_keywords():
    prompt = "The chart illustrates renewable energy consumption in Europe. Summarize the main trends."
    # ~160 words: passes task1 (150), fails task2 (250)
    body = (
        "Overall, renewable energy consumption increased steadily across Europe between 2010 and 2020. "
        "For example, solar and wind power rose by 25% according to regional data. "
    ) * 7
    essay = preprocess_text(body)
    assert 150 <= len(essay.word_tokens) < 250

    res_t1 = analyze_task_response(prompt, essay, task_type="task1", embedding_method="tfidf")
    res_t2 = analyze_task_response(prompt, essay, task_type="task2", embedding_method="tfidf")

    assert res_t1.min_word_target == 150
    assert res_t1.meets_word_count is True
    assert res_t1.has_thesis_signal is True
    assert res_t2.min_word_target == 250
    assert res_t2.meets_word_count is False

    # Generic instruction words must be excluded from prompt_keywords
    assert "chart" not in res_t1.prompt_keywords
    assert "summarize" not in res_t1.prompt_keywords
    assert "renewable" in res_t1.prompt_keywords
    assert "energy" in res_t1.prompt_keywords
    assert "europe" in res_t1.prompt_keywords


def test_optional_sbert_encoding():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pytest.skip("sentence-transformers not installed")

    embs, label = encode_texts(["I like solar energy.", "Solar power is clean."], method="sbert")
    assert embs.shape[0] == 2
    assert label in {"sentence-bert (all-MiniLM-L6-v2)", "tfidf"}
