"""End-to-end tests for Module 6 scoring and FastAPI endpoints."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.nlp import coherence as coherence_mod
from backend.nlp import scoring, task_response as task_response_mod
from backend.nlp.coherence import _encode_tfidf
from backend.schemas import (
    AnalyzeResponse,
    CoherenceResult,
    GrammarResult,
    LexicalResult,
    SyntaxResult,
    TaskResponseResult,
)


def _sample_results(
    *,
    word_count: int = 280,
    error_rate: float = 1.5,
    off_topic: bool = False,
) -> tuple[LexicalResult, GrammarResult, SyntaxResult, CoherenceResult, TaskResponseResult]:
    lexical = LexicalResult(
        word_count=word_count,
        unique_words=160,
        academic_word_count=24,
        academic_word_ratio=0.085,
        academic_words_found=["benefit", "significant", "policy"],
        ttr=0.57,
        mtld=78.0,
        vocabulary_diversity=0.72,
        advanced_word_count=45,
        advanced_words_found=["substantial", "sustainability"],
        repeated_words=[],
        top_collocations=[],
        tfidf_keywords=["remote", "work"],
        feedback=["Strong academic vocabulary usage."],
    )
    grammar = GrammarResult(
        total_errors=int(round(word_count * error_rate / 100.0)),
        error_rate_per_100_words=error_rate,
        errors_by_category={"article_error": 1} if error_rate > 0 else {},
        errors=[],
        feedback=["Relatively low error density."],
    )
    syntax = SyntaxResult(
        total_sentences=14,
        avg_sentence_length=20.0,
        simple_count=4,
        compound_count=4,
        complex_count=6,
        simple_ratio=0.29,
        compound_ratio=0.29,
        complex_ratio=0.42,
        subordinate_clause_count=8,
        passive_voice_count=2,
        passive_voice_ratio=0.14,
        structure_diversity=0.82,
        feedback=["Good balance of sentence structures."],
    )
    coherence = CoherenceResult(
        paragraph_count=4,
        linking_word_count=8,
        linking_words_by_category={
            "addition": ["furthermore"],
            "contrast": ["however"],
            "cause_effect": ["therefore"],
            "example": ["for example"],
            "sequence_conclusion": ["in conclusion"],
        },
        avg_adjacent_similarity=0.48,
        adjacent_similarities=[],
        alerts=[],
        embedding_method="tfidf",
        feedback=["Well-structured into 4 paragraphs."],
    )
    task_resp = TaskResponseResult(
        prompt_essay_similarity=0.15 if off_topic else 0.62,
        keyword_coverage_ratio=0.10 if off_topic else 0.78,
        prompt_keywords=["remote", "work", "advantage", "disadvantage"],
        covered_keywords=[] if off_topic else ["remote", "work", "advantage"],
        missing_keywords=["remote", "work", "advantage", "disadvantage"] if off_topic else ["disadvantage"],
        min_word_target=250,
        meets_word_count=word_count >= 250,
        has_thesis_signal=not off_topic,
        has_supporting_examples=not off_topic,
        paragraph_relevances=[0.15] * 4 if off_topic else [0.6, 0.65, 0.58, 0.62],
        off_topic_warning=off_topic,
        embedding_method="tfidf",
        feedback=["Strong semantic relevance to the prompt."],
    )
    return lexical, grammar, syntax, coherence, task_resp


def test_round_ielts_band():
    assert scoring.round_ielts_band(6.125) == 6.0
    assert scoring.round_ielts_band(6.25) == 6.5
    assert scoring.round_ielts_band(6.625) == 6.5
    assert scoring.round_ielts_band(6.75) == 7.0
    assert scoring.round_ielts_band(0.2) == 1.0
    assert scoring.round_ielts_band(9.8) == 9.0


def test_extract_features_and_predict_band():
    results = _sample_results()
    features = scoring.extract_features(*results)
    assert set(scoring.FEATURE_NAMES).issubset(features.keys())
    assert all(isinstance(v, float) and math.isfinite(v) for v in features.values())

    pred = scoring.predict_band(*results, scoring_mode="rule")
    assert 4.0 <= pred.scores.overall <= 9.0
    assert pred.scoring_mode == "rule"
    assert 3 <= len(pred.summary_feedback) <= 5

    # Off-topic essay should receive a lower Task Response score.
    off_topic_pred = scoring.predict_band(*_sample_results(off_topic=True), scoring_mode="rule")
    assert off_topic_pred.scores.task_response < pred.scores.task_response

    # ML mode falls back cleanly if model artifact does not exist.
    if not scoring.MODEL_PATH.exists():
        ml_pred = scoring.predict_band(*results, scoring_mode="ml")
        assert ml_pred.scoring_mode == "rule"
        assert ml_pred.ml_available is False


def test_train_ml_models_smoke():
    X = [
        scoring.extract_features(*_sample_results(word_count=280, error_rate=1.0)),
        scoring.extract_features(*_sample_results(word_count=200, error_rate=6.0, off_topic=True)),
        scoring.extract_features(*_sample_results(word_count=260, error_rate=2.5)),
        scoring.extract_features(*_sample_results(word_count=150, error_rate=8.0, off_topic=True)),
    ]
    y = [7.5, 5.0, 6.5, 4.5]
    models = scoring.train_ml_models(X, y)
    assert set(models.keys()) == {"linear_regression", "random_forest", "svr"}
    for model in models.values():
        pred = model.predict([[X[0][name] for name in scoring.FEATURE_NAMES]])
        assert len(pred) == 1 and math.isfinite(float(pred[0]))


def test_api_endpoints(monkeypatch):
    def _fast_encode(texts: list[str], method: str = "sbert"):
        return _encode_tfidf(texts), "tfidf"

    monkeypatch.setattr(coherence_mod, "encode_texts", _fast_encode)
    monkeypatch.setattr(task_response_mod, "encode_texts", _fast_encode)

    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()
    assert len(samples) == 3
    assert {s["task_type"] for s in samples} == {"task1", "task2"}

    sample = samples[1]
    analyze_resp = client.post(
        "/api/analyze",
        json={
            "task_type": sample["task_type"],
            "prompt": sample["prompt"],
            "essay": sample["essay"],
            "scoring_mode": "rule",
        },
    )
    assert analyze_resp.status_code == 200
    parsed = AnalyzeResponse.model_validate(analyze_resp.json())
    assert parsed.task_type == "task2"
    assert 1.0 <= parsed.band_prediction.scores.overall <= 9.0
    assert 3 <= len(parsed.band_prediction.summary_feedback) <= 5

    history_resp = client.get("/api/history?limit=5")
    assert history_resp.status_code == 200
    history_items = history_resp.json()
    assert len(history_items) >= 1
    assert history_items[0]["overall_band"] == parsed.band_prediction.scores.overall


def test_task1_transport_reference_benchmark():
    """Reference test case: Band 7.5-8.0 IELTS Task 1 Transport essay."""
    from backend.nlp.coherence import analyze_coherence
    from backend.nlp.grammar import analyze_grammar
    from backend.nlp.lexical import analyze_lexical
    from backend.nlp.preprocess import preprocess_text
    from backend.nlp.scoring import predict_band
    from backend.nlp.syntax import analyze_syntax
    from backend.nlp.task_response import analyze_task_response

    prompt = (
        "The chart illustrates the percentage of commuters using three modes of transport "
        "(car, bus, and bicycle) in a European city between 1990 and 2020. "
        "Summarize the information by selecting and reporting the main features, "
        "and make comparisons where relevant."
    )
    essay_text = (
        "The chart compares the proportion of commuters travelling by car, bus, and bicycle "
        "in a European city over a thirty-year period from 1990 to 2020.\n\n"
        "Overall, private cars remained the most popular mode of transport throughout the "
        "entire period, despite declining continuously. By contrast, bicycle usage followed "
        "the opposite trajectory, increasing threefold by 2020, whereas bus patronage showed "
        "moderate fluctuations.\n\n"
        "In 1990, cars accounted for roughly 65% of all daily journeys. However, this figure "
        "experienced a gradual but uninterrupted decline over the next three decades. "
        "Notably, the share fell to 55% in 2000 and subsequently dropped to 45% by 2020 as "
        "urban congestion charges discouraged private driving.\n\n"
        "Conversely, cycling rose sharply from just 8% in 1990 to 24% in 2020, driven by "
        "expanded bike lanes and environmental awareness. Meanwhile, bus travel began at 27% "
        "in 1990, rose slightly to 32% in 2005, and finished at 31% in 2020, remaining the "
        "second most common option for urban commuters."
    )
    preprocessed = preprocess_text(essay_text)
    lexical = analyze_lexical(preprocessed)
    grammar = analyze_grammar(preprocessed)
    syntax = analyze_syntax(preprocessed)
    coherence = analyze_coherence(preprocessed, embedding_method="sbert")
    task_resp = analyze_task_response(prompt, preprocessed, task_type="task1", embedding_method="sbert")
    prediction = predict_band(lexical, grammar, syntax, coherence, task_resp, scoring_mode="rule")

    assert coherence.paragraph_roles == ["introduction", "overview", "body", "body"]
    assert coherence.linking_word_count >= 6
    assert 7.0 <= prediction.scores.task_response <= 8.5
    assert 7.0 <= prediction.scores.coherence_cohesion <= 8.5
    assert 7.0 <= prediction.scores.lexical_resource <= 8.5
    assert 7.0 <= prediction.scores.grammatical_range <= 8.5
    assert 7.0 <= prediction.scores.overall <= 8.5
