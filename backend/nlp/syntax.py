"""Module 3: Syntactic Complexity analysis using spaCy dependency parsing."""

import math
from spacy.tokens import Span

from backend.nlp.preprocess import PreprocessedEssay
from backend.schemas import SyntaxResult

SUBORDINATE_DEPS = {"advcl", "ccomp", "acl", "relcl", "csubj"}
COORDINATING_CONJUNCTIONS = {"and", "but", "or", "so", "yet", "nor"}


def _count_subordinate_clauses(sent: Span) -> int:
    """Count distinct subordinate clause markers/heads inside a sentence."""
    count = 0
    for tok in sent:
        if tok.dep_ in SUBORDINATE_DEPS:
            count += 1
        elif tok.dep_ == "xcomp" and any(c.dep_ == "mark" and c.lower_ != "to" for c in tok.children):
            count += 1
        elif tok.dep_ == "mark" and tok.lower_ != "to" and tok.head.dep_ not in (SUBORDINATE_DEPS | {"xcomp"}):
            count += 1
    return count


def _is_compound(sent: Span) -> bool:
    """Detect coordinated independent clauses (conj verb joined with a coordinating conjunction)."""
    for tok in sent:
        if tok.dep_ == "conj" and tok.pos_ in {"VERB", "AUX"}:
            has_subject = any(c.dep_ in {"nsubj", "nsubjpass"} for c in tok.children)
            has_cc = any(c.dep_ == "cc" and c.lower_ in COORDINATING_CONJUNCTIONS for c in tok.head.children)
            if has_subject or has_cc:
                return True
    return False


def _count_t_units(sent: Span) -> int:
    """Count T-units (main independent clauses plus their attached subordinate clauses)."""
    t_units = 1
    for tok in sent:
        if tok.dep_ == "conj" and tok.pos_ in {"VERB", "AUX"}:
            has_own_subject = any(c.dep_ in {"nsubj", "nsubjpass", "expl"} for c in tok.children)
            if has_own_subject:
                t_units += 1
    return t_units


def _has_passive_voice(sent: Span) -> bool:
    """Return True if sentence contains passive subject or passive auxiliary dependency."""
    return any(tok.dep_ in {"nsubjpass", "auxpass"} for tok in sent)


def _classify_sentence(sent: Span) -> tuple[str, int, bool]:
    """Return (structure_type, subordinate_clause_count, is_passive)."""
    sub_count = _count_subordinate_clauses(sent)
    is_passive = _has_passive_voice(sent)
    if sub_count > 0:
        return ("complex", sub_count, is_passive)
    if _is_compound(sent):
        return ("compound", 0, is_passive)
    return ("simple", 0, is_passive)


def _normalized_entropy(counts: list[int]) -> float:
    """Compute Shannon entropy normalized to [0.0, 1.0]."""
    total = sum(counts)
    nonzero = [c for c in counts if c > 0]
    if total == 0 or len(nonzero) <= 1:
        return 0.0
    entropy = -sum((c / total) * math.log2(c / total) for c in nonzero)
    max_entropy = math.log2(len(counts))
    return round(entropy / max_entropy, 4) if max_entropy > 0 else 0.0


def _build_feedback(
    total: int,
    avg_len: float,
    complex_ratio: float,
    simple_ratio: float,
    passive_ratio: float,
    diversity: float,
) -> list[str]:
    if total == 0:
        return ["No sentences found to analyze."]

    feedback: list[str] = []
    if simple_ratio > 0.6:
        feedback.append("Over half of your sentences are simple; combine some related ideas using subordinate or relative clauses.")
    elif complex_ratio > 0.7:
        feedback.append("Most sentences are complex; mix in a few crisp simple sentences so the prose stays clear and readable.")
    else:
        feedback.append("Good balance of sentence structures; remember that longer or more complex sentences only help when they remain clear and accurate.")

    if avg_len > 28:
        feedback.append(f"Average sentence length is high ({avg_len:.1f} words); verify that long sentences do not lose clarity.")
    elif avg_len < 12:
        feedback.append(f"Average sentence length is short ({avg_len:.1f} words); vary rhythm with occasional compound or complex sentences.")

    if passive_ratio == 0 and total >= 5:
        feedback.append("No passive voice detected; consider using passive structures occasionally for objective academic tone.")
    if diversity >= 0.7:
        feedback.append("Strong syntactic variety across simple, compound, complex, and passive forms.")
    return feedback


def analyze_syntax(essay: PreprocessedEssay) -> SyntaxResult:
    """Classify sentences and compute syntactic complexity metrics."""
    sentences = essay.sentences
    total = len(sentences)
    if total == 0:
        return SyntaxResult(
            total_sentences=0,
            avg_sentence_length=0.0,
            simple_count=0,
            compound_count=0,
            complex_count=0,
            simple_ratio=0.0,
            compound_ratio=0.0,
            complex_ratio=0.0,
            subordinate_clause_count=0,
            passive_voice_count=0,
            passive_voice_ratio=0.0,
            structure_diversity=0.0,
            feedback=["No sentences found to analyze."],
        )

    simple_count = 0
    compound_count = 0
    complex_count = 0
    subordinate_clause_count = 0
    passive_voice_count = 0
    t_unit_count = 0
    total_words = 0

    for sent in sentences:
        total_words += sum(1 for t in sent if t.is_alpha)
        label, sub_count, is_passive = _classify_sentence(sent)
        t_unit_count += _count_t_units(sent)
        if label == "complex":
            complex_count += 1
        elif label == "compound":
            compound_count += 1
        else:
            simple_count += 1
        subordinate_clause_count += sub_count
        if is_passive:
            passive_voice_count += 1

    clause_count = t_unit_count + subordinate_clause_count
    mlt = round(total_words / max(t_unit_count, 1), 2)
    mlc = round(total_words / max(clause_count, 1), 2)
    clauses_per_t_unit = round(clause_count / max(t_unit_count, 1), 4)
    dependent_clauses_per_clause = round(subordinate_clause_count / max(clause_count, 1), 4)
    subordination_index = round(subordinate_clause_count / max(t_unit_count, 1), 4)

    avg_len = round(total_words / total, 2)
    simple_ratio = round(simple_count / total, 4)
    compound_ratio = round(compound_count / total, 4)
    complex_ratio = round(complex_count / total, 4)
    passive_ratio = round(passive_voice_count / total, 4)
    # Normalized Shannon entropy over simple, compound, complex, and passive counts.
    diversity = _normalized_entropy([simple_count, compound_count, complex_count, passive_voice_count])

    return SyntaxResult(
        total_sentences=total,
        avg_sentence_length=avg_len,
        simple_count=simple_count,
        compound_count=compound_count,
        complex_count=complex_count,
        simple_ratio=simple_ratio,
        compound_ratio=compound_ratio,
        complex_ratio=complex_ratio,
        subordinate_clause_count=subordinate_clause_count,
        passive_voice_count=passive_voice_count,
        passive_voice_ratio=passive_ratio,
        structure_diversity=diversity,
        t_unit_count=t_unit_count,
        clause_count=clause_count,
        mlt=mlt,
        mlc=mlc,
        clauses_per_t_unit=clauses_per_t_unit,
        dependent_clauses_per_clause=dependent_clauses_per_clause,
        subordination_index=subordination_index,
        feedback=_build_feedback(total, avg_len, complex_ratio, simple_ratio, passive_ratio, diversity),
    )
