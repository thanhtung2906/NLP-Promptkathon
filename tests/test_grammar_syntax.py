"""Unit tests for Module 2 (grammar) and Module 3 (syntax)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.nlp.grammar import analyze_grammar, check_with_languagetool
from backend.nlp.preprocess import preprocess_text
from backend.nlp.syntax import analyze_syntax


def _assert_offsets_aligned(text: str, result):
    essay = preprocess_text(text)
    for err in result.errors:
        assert 0 <= err.start_char <= err.end_char <= len(essay.cleaned_text), err
        assert essay.cleaned_text[err.start_char:err.end_char] == err.error_text, err
        assert err.source == "rule_based"


def test_subject_verb_agreement():
    text = "She go to school every day. They goes to work. The students is happy. He have a car."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("subject_verb_agreement", 0) >= 4
    _assert_offsets_aligned(text, result)


def test_article_errors():
    text = "I ate a apple and saw an university. She bought the a book."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("article_error", 0) >= 3
    _assert_offsets_aligned(text, result)


def test_tense_errors():
    text = "She can goes there tomorrow. He did went home. Yesterday I go to the park."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("tense_error", 0) >= 3
    _assert_offsets_aligned(text, result)


def test_singular_plural_errors():
    text = "Many student failed the test. One of the student left early. Each students passed."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("singular_plural_error", 0) >= 3
    _assert_offsets_aligned(text, result)


def test_preposition_errors():
    text = "We should discuss about this issue. It depends in the weather. She is good in math."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("preposition_error", 0) >= 3
    _assert_offsets_aligned(text, result)


def test_word_order_errors():
    text = "I saw the the dog. She always is late. This is very much important."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("word_order_error", 0) >= 2
    _assert_offsets_aligned(text, result)


def test_sentence_structure_errors():
    fragment = "Walking down the quiet street near the river."
    essay = preprocess_text(fragment)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("sentence_structure_error", 0) >= 1
    _assert_offsets_aligned(fragment, result)


def test_punctuation_errors():
    text = "this is a test , right.."
    essay = preprocess_text(text)
    result = analyze_grammar(essay)
    assert result.errors_by_category.get("punctuation_error", 0) >= 3
    _assert_offsets_aligned(text, result)


def test_languagetool_graceful_fallback():
    res = check_with_languagetool("She go to school.")
    assert isinstance(res, list)


def test_syntax_classification_and_passive():
    text = (
        "The cat slept peacefully. "
        "I finished my essay, and my friend checked the grammar. "
        "Although it rained heavily, the match continued because the fans refused to leave. "
        "The final report was written by the committee."
    )
    essay = preprocess_text(text)
    result = analyze_syntax(essay)
    assert result.total_sentences == 4
    assert result.simple_count >= 1
    assert result.compound_count >= 1
    assert result.complex_count >= 1
    assert result.subordinate_clause_count >= 1
    assert result.passive_voice_count == 1
    assert 0.0 <= result.structure_diversity <= 1.0
    assert abs((result.simple_ratio + result.compound_ratio + result.complex_ratio) - 1.0) < 0.01
    assert len(result.feedback) >= 1
