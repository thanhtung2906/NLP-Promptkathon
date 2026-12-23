"""Unit tests for Module 1: Lexical Resource Analysis."""

import pytest

from backend.nlp.lexical import analyze_lexical, compute_mtld, load_awl
from backend.nlp.preprocess import preprocess_text
from backend.schemas import LexicalResult


def test_load_awl_contains_core_words():
    awl = load_awl()
    assert len(awl) >= 550
    for word in ("analyze", "significant", "environment", "policy", "demonstrate"):
        assert word in awl


def test_empty_essay():
    essay = preprocess_text("")
    result = analyze_lexical(essay)
    assert isinstance(result, LexicalResult)
    assert result.word_count == 0
    assert result.unique_words == 0
    assert result.academic_word_count == 0
    assert result.academic_word_ratio == 0.0
    assert result.ttr == 0.0
    assert result.mtld == 0.0
    assert result.vocabulary_diversity == 0.0
    assert result.repeated_words == []
    assert result.top_collocations == []
    assert result.tfidf_keywords == []
    assert len(result.feedback) >= 2


def test_short_single_sentence_essay():
    essay = preprocess_text("Technology plays a significant role in modern education.")
    result = analyze_lexical(essay)
    assert result.word_count == 8
    assert result.unique_words == 8
    assert "significant" in result.academic_words_found
    assert "role" in result.academic_words_found
    assert 0.0 < result.ttr <= 1.0
    assert result.mtld >= 0.0
    assert 0.0 <= result.vocabulary_diversity <= 1.0
    assert len(result.tfidf_keywords) > 0


def test_awl_repeated_collocations_and_tfidf():
    text = (
        "Higher education plays a crucial role in modern society. "
        "Many important people argue that important government policies improve education. "
        "This important issue demonstrates how significant investment can enhance academic outcomes.\n\n"
        "Furthermore, environmental research provides clear evidence that sustainable strategies "
        "reduce pollution and protect natural resources for future generations."
    )
    essay = preprocess_text(text)
    result = analyze_lexical(essay)

    assert result.word_count > 40
    assert result.academic_word_count >= 5
    assert 0.0 < result.academic_word_ratio <= 1.0
    for w in ("crucial", "role", "demonstrate", "significant", "research", "strategy", "resource"):
        assert w in result.academic_words_found

    assert 0.0 <= result.ttr <= 1.0
    assert result.mtld > 0.0
    assert 0.0 <= result.vocabulary_diversity <= 1.0
    assert result.advanced_word_count > 0

    repeated_lemmas = {item.word for item in result.repeated_words}
    assert "important" in repeated_lemmas
    imp_item = next(item for item in result.repeated_words if item.word == "important")
    assert imp_item.count == 3
    assert imp_item.pos == "ADJ"
    assert len(imp_item.suggestions) > 0
    assert "important" not in [s.lower() for s in imp_item.suggestions]

    assert len(result.top_collocations) > 0
    assert len(result.tfidf_keywords) > 0
    assert 2 <= len(result.feedback) <= 4


def test_mtld_distinguishes_diverse_vs_repetitive():
    repetitive = ["good", "bad", "big", "small"] * 25
    diverse = [f"word{i}" for i in range(100)]
    assert compute_mtld(diverse) > compute_mtld(repetitive)
    assert compute_mtld([]) == 0.0
