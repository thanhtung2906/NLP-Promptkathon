"""Module 6: IELTS Band Prediction (rule-based rubric + optional scikit-learn ML models)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from backend.nlp.coherence import encode_texts
from backend.schemas import (
    BandPredictionResult,
    CoherenceResult,
    CriterionScores,
    GrammarResult,
    LexicalResult,
    SyntaxResult,
    TaskResponseResult,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "band_model.joblib"
CRITERIA: tuple[str, ...] = (
    "task_response",
    "coherence_cohesion",
    "lexical_resource",
    "grammatical_range",
)

_CRITERION_LABELS = {
    "task_response": "Task Response",
    "coherence_cohesion": "Coherence & Cohesion",
    "lexical_resource": "Lexical Resource",
    "grammatical_range": "Grammatical Range & Accuracy",
}


def round_ielts_band(score: float) -> float:
    """Clamp to [1.0, 9.0] and apply official IELTS rounding to nearest 0.5 (.25 -> .5, .75 -> next int)."""
    clamped = max(1.0, min(9.0, float(score)))
    return math.floor(clamped * 2.0 + 0.5) / 2.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _norm(value: float, low: float, high: float) -> float:
    """Linearly scale value from [low, high] into [0.0, 1.0]."""
    if high <= low:
        return 0.0
    return _clamp((value - low) / (high - low), 0.0, 1.0)


def _get_feat(f: dict[str, float], key: str, fallback: float) -> float:
    """Explicit None check so valid 0.0 feature values never silently trigger fallbacks."""
    val = f.get(key)
    return fallback if val is None else float(val)


def extract_features(
    lexical: LexicalResult,
    grammar: GrammarResult,
    syntax: SyntaxResult,
    coherence: CoherenceResult,
    task_response: TaskResponseResult,
) -> dict[str, float]:
    """Extract a flat numeric feature dictionary from modules 1-5 for rule-based and ML scoring."""
    word_count = float(lexical.word_count)
    advanced_ratio = lexical.advanced_word_count / word_count if word_count > 0 else 0.0
    min_target = float(max(task_response.min_word_target, 1))
    word_count_ratio = word_count / min_target
    linking_category_count = float(
        sum(1 for items in coherence.linking_words_by_category.values() if items)
    )
    repetition_alerts = float(sum(1 for a in coherence.alerts if a.alert_type == "repetition"))
    topic_shift_alerts = float(sum(1 for a in coherence.alerts if a.alert_type == "topic_shift"))
    avg_para_rel = (
        float(sum(task_response.paragraph_relevances) / len(task_response.paragraph_relevances))
        if task_response.paragraph_relevances
        else task_response.prompt_essay_similarity
    )

    return {
        # Lexical
        "word_count": word_count,
        "unique_words": float(lexical.unique_words),
        "academic_word_ratio": float(lexical.academic_word_ratio),
        "ttr": float(lexical.ttr),
        # Cap MTLD at 150 in ML feature vector to prevent extreme outlier collapse on zero-repetition Band 8+ essays
        "mtld": round(min(float(lexical.mtld), 150.0), 2),
        "mattr": float(lexical.mattr),
        "hdd": float(lexical.hdd),
        "vocabulary_diversity": float(lexical.vocabulary_diversity),
        "advanced_word_ratio": round(advanced_ratio, 4),
        "repeated_word_count": float(len(lexical.repeated_words)),
        "collocation_count": float(len(lexical.top_collocations)),
        # Grammar
        "total_errors": float(grammar.total_errors),
        "error_rate_per_100_words": float(grammar.error_rate_per_100_words),
        "error_category_count": float(len(grammar.errors_by_category)),
        # Syntax
        "total_sentences": float(syntax.total_sentences),
        "avg_sentence_length": float(syntax.avg_sentence_length),
        "simple_ratio": float(syntax.simple_ratio),
        "compound_ratio": float(syntax.compound_ratio),
        "complex_ratio": float(syntax.complex_ratio),
        "subordinate_clause_count": float(syntax.subordinate_clause_count),
        "passive_voice_ratio": float(syntax.passive_voice_ratio),
        "structure_diversity": float(syntax.structure_diversity),
        "mlt": float(syntax.mlt),
        "mlc": float(syntax.mlc),
        "clauses_per_t_unit": float(syntax.clauses_per_t_unit),
        "dependent_clauses_per_clause": float(syntax.dependent_clauses_per_clause),
        "subordination_index": float(syntax.subordination_index),
        # Coherence
        "paragraph_count": float(coherence.paragraph_count),
        "paragraph_structure_score": float(coherence.coherence_subscores.get("paragraph_structure", 0.0)),
        "linking_word_count": float(coherence.linking_word_count),
        "linking_category_count": linking_category_count,
        "linking_words_score": float(coherence.coherence_subscores.get("linking_words", 0.0)),
        "avg_adjacent_similarity": float(coherence.avg_adjacent_similarity),
        "intra_paragraph_similarity": float(coherence.intra_paragraph_similarity),
        "semantic_similarity_score": float(coherence.coherence_subscores.get("semantic_similarity", 0.0)),
        "logical_flow_score": float(coherence.logical_flow_score),
        "coherence_alert_count": float(len(coherence.alerts)),
        "repetition_alert_count": repetition_alerts,
        "topic_shift_alert_count": topic_shift_alerts,
        # Task response
        "prompt_essay_similarity": float(task_response.prompt_essay_similarity),
        "keyword_coverage_ratio": float(task_response.keyword_coverage_ratio),
        "word_count_ratio": round(word_count_ratio, 4),
        "meets_word_count": 1.0 if task_response.meets_word_count else 0.0,
        "has_thesis_signal": 1.0 if task_response.has_thesis_signal else 0.0,
        "has_supporting_examples": 1.0 if task_response.has_supporting_examples else 0.0,
        "avg_paragraph_relevance": round(avg_para_rel, 4),
        "off_topic_warning": 1.0 if task_response.off_topic_warning else 0.0,
    }


FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "unique_words",
    "academic_word_ratio",
    "ttr",
    "mtld",
    "mattr",
    "hdd",
    "vocabulary_diversity",
    "advanced_word_ratio",
    "repeated_word_count",
    "collocation_count",
    "total_errors",
    "error_rate_per_100_words",
    "error_category_count",
    "total_sentences",
    "avg_sentence_length",
    "simple_ratio",
    "compound_ratio",
    "complex_ratio",
    "subordinate_clause_count",
    "passive_voice_ratio",
    "structure_diversity",
    "mlt",
    "mlc",
    "clauses_per_t_unit",
    "dependent_clauses_per_clause",
    "subordination_index",
    "paragraph_count",
    "paragraph_structure_score",
    "linking_word_count",
    "linking_category_count",
    "linking_words_score",
    "avg_adjacent_similarity",
    "intra_paragraph_similarity",
    "semantic_similarity_score",
    "logical_flow_score",
    "coherence_alert_count",
    "repetition_alert_count",
    "topic_shift_alert_count",
    "prompt_essay_similarity",
    "keyword_coverage_ratio",
    "word_count_ratio",
    "meets_word_count",
    "has_thesis_signal",
    "has_supporting_examples",
    "avg_paragraph_relevance",
    "off_topic_warning",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "lexical": (
        "word_count",
        "unique_words",
        "academic_word_ratio",
        "ttr",
        "mtld",
        "mattr",
        "hdd",
        "vocabulary_diversity",
        "advanced_word_ratio",
        "repeated_word_count",
        "collocation_count",
    ),
    "grammar": (
        "total_errors",
        "error_rate_per_100_words",
        "error_category_count",
    ),
    "syntax": (
        "total_sentences",
        "avg_sentence_length",
        "simple_ratio",
        "compound_ratio",
        "complex_ratio",
        "subordinate_clause_count",
        "passive_voice_ratio",
        "structure_diversity",
        "mlt",
        "mlc",
        "clauses_per_t_unit",
        "dependent_clauses_per_clause",
        "subordination_index",
    ),
    "coherence": (
        "paragraph_count",
        "paragraph_structure_score",
        "linking_word_count",
        "linking_category_count",
        "linking_words_score",
        "avg_adjacent_similarity",
        "intra_paragraph_similarity",
        "semantic_similarity_score",
        "logical_flow_score",
        "coherence_alert_count",
        "repetition_alert_count",
        "topic_shift_alert_count",
    ),
    "task_response": (
        "prompt_essay_similarity",
        "keyword_coverage_ratio",
        "word_count_ratio",
        "meets_word_count",
        "has_thesis_signal",
        "has_supporting_examples",
        "avg_paragraph_relevance",
        "off_topic_warning",
    ),
}


def _length_cap(word_count_ratio: float) -> float:
    """Under-length essays cannot achieve high IELTS bands regardless of local signals."""
    if word_count_ratio >= 0.95:
        return 8.5
    if word_count_ratio >= 0.75:
        return 7.5
    if word_count_ratio >= 0.55:
        return 6.5
    return 5.5


def _score_task_response(f: dict[str, float]) -> float:
    sim_s = _norm(f["prompt_essay_similarity"], 0.30, 0.78)
    kw_s = _norm(f["keyword_coverage_ratio"], 0.15, 0.85)
    wc_s = _norm(f["word_count_ratio"], 0.40, 1.05)
    para_s = _norm(f["avg_paragraph_relevance"], 0.25, 0.72)
    structure_bonus = 0.5 * f["has_thesis_signal"] + 0.5 * f["has_supporting_examples"]

    weighted = 0.30 * sim_s + 0.25 * kw_s + 0.25 * wc_s + 0.20 * para_s
    raw = 3.5 + 4.0 * weighted + 0.8 * structure_bonus
    if f["off_topic_warning"] > 0.5 or f["word_count_ratio"] < 0.4:
        return round_ielts_band(_clamp(raw - 1.2, 3.0, 5.0))
    return round_ielts_band(_clamp(raw, 4.0, _length_cap(f["word_count_ratio"])))


def _score_coherence(f: dict[str, float]) -> float:
    """4-group Coherence & Cohesion rubric:
    Paragraph Structure (20%) + Linking Words (20%) + Semantic Similarity (30%) + Logical Flow (30%).
    """
    para_s = _get_feat(f, "paragraph_structure_score", _norm(f["paragraph_count"], 1.0, 4.0))
    link_fallback = (
        0.55 * _norm(f["linking_category_count"], 0.0, 3.0)
        + 0.45 * _norm(f["linking_word_count"] / max(f["total_sentences"], 1.0), 0.0, 0.45)
    )
    link_s = _get_feat(f, "linking_words_score", link_fallback)
    # Smooth semantic band peaking at 0.45-0.72 (avoids giving 1.0 to weak low-cohesion drafts)
    intra = _get_feat(f, "intra_paragraph_similarity", f["avg_adjacent_similarity"])
    if 0.45 <= intra <= 0.72:
        sem_s = 1.0
    elif intra < 0.45:
        sem_s = _norm(intra, 0.10, 0.45)
    else:
        sem_s = _norm(1.0 - intra, 0.0, 0.28)

    flow_s = _get_feat(f, "logical_flow_score", sem_s)

    weighted = 0.20 * para_s + 0.20 * link_s + 0.30 * sem_s + 0.30 * flow_s
    alert_penalty = min(1.2, 0.25 * f["coherence_alert_count"])
    raw = 3.5 + 4.8 * weighted - alert_penalty
    low_bound = 3.0 if (f["paragraph_count"] <= 1 and f["word_count"] < 100) else 4.0
    return round_ielts_band(_clamp(raw, low_bound, _length_cap(f["word_count_ratio"])))


def _score_lexical(f: dict[str, float]) -> float:
    """Balanced Lexical Resource rubric combining AWL, diversity (TTR/MTLD), advanced vocab,
    collocations, and a calibrated repetition penalty (allowing essential topic words).
    """
    awl_s = _norm(f["academic_word_ratio"], 0.02, 0.12)
    div_s = _norm(f["vocabulary_diversity"], 0.35, 0.85)
    mtld_s = _norm(f["mtld"], 35.0, 95.0)
    adv_s = _norm(f["advanced_word_ratio"], 0.08, 0.24)
    colloc_s = _norm(f.get("collocation_count", 0.0), 4.0, 10.0)
    excess_rep = max(0.0, f["repeated_word_count"] - 2.0)
    rep_penalty = min(1.0, 0.15 * excess_rep)

    weighted = 0.20 * awl_s + 0.20 * div_s + 0.20 * mtld_s + 0.25 * adv_s + 0.15 * colloc_s
    raw = 3.5 + 4.8 * weighted - rep_penalty
    low_bound = 3.0 if f["word_count"] < 60 else 4.0
    return round_ielts_band(_clamp(raw, low_bound, _length_cap(f["word_count_ratio"])))


def _score_grammar(f: dict[str, float]) -> float:
    # Lower error rate -> higher accuracy score.
    acc_s = 1.0 - _norm(f["error_rate_per_100_words"], 0.0, 8.0)
    complex_s = _norm(f["complex_ratio"], 0.15, 0.65)
    div_s = _norm(f["structure_diversity"], 0.25, 0.85)
    passive_s = _norm(f["passive_voice_ratio"], 0.0, 0.25)

    avg_len = f["avg_sentence_length"]
    if 16.0 <= avg_len <= 24.0:
        len_s = 1.0
    elif avg_len < 16.0:
        len_s = _norm(avg_len, 7.0, 16.0)
    else:
        len_s = _norm(38.0 - avg_len, 0.0, 14.0)

    raw = 3.5 + 4.8 * (0.50 * acc_s + 0.20 * complex_s + 0.15 * div_s + 0.05 * passive_s + 0.10 * len_s)
    low_bound = 3.0 if f["word_count"] < 60 else 4.0
    return round_ielts_band(_clamp(raw, low_bound, _length_cap(f["word_count_ratio"])))


def predict_band_rule_based(
    lexical: LexicalResult,
    grammar: GrammarResult,
    syntax: SyntaxResult,
    coherence: CoherenceResult,
    task_response: TaskResponseResult,
) -> CriterionScores:
    """Compute explainable rule-based IELTS criterion scores and overall band."""
    features = extract_features(lexical, grammar, syntax, coherence, task_response)
    tr = _score_task_response(features)
    cc = _score_coherence(features)
    lr = _score_lexical(features)
    gra = _score_grammar(features)
    overall = round_ielts_band((tr + cc + lr + gra) / 4.0)
    return CriterionScores(
        task_response=tr,
        coherence_cohesion=cc,
        lexical_resource=lr,
        grammatical_range=gra,
        overall=overall,
    )


def _to_feature_array(feature_matrix: Any) -> np.ndarray:
    """Convert a list of feature dicts or array-like matrix into a 2D float numpy array."""
    if isinstance(feature_matrix, list) and feature_matrix and isinstance(feature_matrix[0], dict):
        rows = [[float(row.get(name, 0.0)) for name in FEATURE_NAMES] for row in feature_matrix]
        return np.asarray(rows, dtype=np.float64)
    return np.asarray(feature_matrix, dtype=np.float64)


def build_ml_estimators(random_state: int = 42) -> dict[str, Any]:
    """Return fresh candidate regressors for band prediction experiments."""
    return {
        "linear_regression": LinearRegression(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=random_state),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.05, random_state=random_state
        ),
        "svr": make_pipeline(StandardScaler(), SVR(kernel="rbf")),
    }


def train_ml_models(feature_matrix: Any, targets: Any) -> dict[str, Any]:
    """Train candidate ML regressors on a single target vector."""
    X = _to_feature_array(feature_matrix)
    y = np.asarray(targets, dtype=np.float64)

    models = build_ml_estimators(random_state=42)
    for model in models.values():
        model.fit(X, y)
    return models


def train_criterion_models(
    feature_matrix: Any,
    criterion_targets: dict[str, Any],
    estimator_name: str = "random_forest",
    random_state: int = 42,
) -> dict[str, Any]:
    """Train one independent model per IELTS criterion (TR, CC, LR, GRA)."""
    X = _to_feature_array(feature_matrix)
    trained: dict[str, Any] = {}
    for crit in CRITERIA:
        est = build_ml_estimators(random_state=random_state)[estimator_name]
        est.fit(X, np.asarray(criterion_targets[crit], dtype=np.float64))
        trained[crit] = est
    return trained


def _build_summary_feedback(
    scores: CriterionScores,
    lexical: LexicalResult,
    grammar: GrammarResult,
    syntax: SyntaxResult,
    coherence: CoherenceResult,
    task_response: TaskResponseResult,
) -> list[str]:
    """Generate 3-4 concrete, prioritized action items instead of repeating visible band numbers."""
    actions: list[str] = []

    if task_response.off_topic_warning:
        actions.append(
            "Re-align your response with the prompt: key prompt terms and paragraph relevance are low."
        )
    elif not task_response.meets_word_count:
        gap = max(1, task_response.min_word_target - lexical.word_count)
        actions.append(
            f"Write at least {gap} more words to reach the {task_response.min_word_target}-word minimum (currently {lexical.word_count})."
        )

    if grammar.total_errors > 0:
        top_cats = sorted(
            grammar.errors_by_category.items(), key=lambda item: item[1], reverse=True
        )[:2]
        cat_summary = " and ".join(
            f"{count} {cat.replace('_', ' ')} issue{'s' if count != 1 else ''}"
            for cat, count in top_cats
        )
        actions.append(
            f"Fix {cat_summary} ({grammar.total_errors} total grammar highlight{'s' if grammar.total_errors != 1 else ''})."
        )

    if lexical.repeated_words:
        top_rep = ", ".join(f"'{r.word}' ({r.count}×)" for r in lexical.repeated_words[:3])
        actions.append(
            f"Vary repeated vocabulary ({top_rep}) using the POS-matched synonyms in Lexical Resource."
        )
    elif lexical.academic_word_ratio < 0.05:
        actions.append(
            f"Incorporate more precise academic vocabulary (currently {lexical.academic_word_ratio * 100:.1f}% AWL)."
        )

    if coherence.paragraph_count < 3 and lexical.word_count >= 120:
        actions.append(
            "Organize ideas into 4 clear paragraphs (Introduction, Overview/Body 1, Body 2, Conclusion)."
        )
    elif coherence.logical_flow_score < 0.5:
        actions.append(
            "Strengthen logical flow with clearer comparison, contrast, or chronological transitions between ideas."
        )
    elif task_response.missing_keywords:
        missing = ", ".join(task_response.missing_keywords[:4])
        actions.append(f"Address uncovered prompt concepts directly: {missing}.")

    if len(actions) < 3 and syntax.complex_ratio < 0.35:
        actions.append(
            f"Combine simple sentences into complex clauses (complex ratio is currently {syntax.complex_ratio * 100:.0f}%)."
        )

    # Ensure at least 3 concrete bullets even on strong essays
    fallback_strengths = [
        f"Word count meets the target ({lexical.word_count}/{task_response.min_word_target} words) with {coherence.paragraph_count} structured paragraphs.",
        f"Grammar accuracy is solid ({grammar.total_errors} issue(s) flagged; {syntax.complex_ratio * 100:.0f}% complex sentences).",
        f"Vocabulary shows healthy variety (MTLD {lexical.mtld:.1f}, {lexical.academic_word_count} AWL terms); refine collocations for Band 8+.",
    ]
    for item in fallback_strengths:
        if len(actions) >= 3:
            break
        actions.append(item)

    return actions[:4]


def _predict_criterion_score(estimator: Any, vec: np.ndarray, z_clip: float = 2.5) -> float:
    """Predict a single criterion score, winsorizing standardized z-scores for RBF SVR
    so extreme out-of-distribution essays (Band 3-4 or 8.5+) cannot collapse back to the intercept.
    """
    steps = getattr(estimator, "named_steps", None)
    if steps and "standardscaler" in steps and "svr" in steps:
        z = steps["standardscaler"].transform(vec)
        z = np.clip(z, -z_clip, z_clip)
        return float(steps["svr"].predict(z)[0])
    return float(estimator.predict(vec)[0])


def _apply_ml_guardrails(raw: dict[str, float], feats: dict[str, float]) -> dict[str, float]:
    """Apply official IELTS rubric caps for extreme cases underrepresented in training data
    (off-topic essays, severe under-length, heavy grammar breakdown, minimal vocabulary).
    """
    out = dict(raw)

    # Off-topic response (IELTS TR Band 3-4 descriptor)
    if feats["off_topic_warning"] > 0.5:
        out["task_response"] = min(out["task_response"], 3.5)

    # Under-length penalty on Task Response
    wcr = feats["word_count_ratio"]
    if wcr < 0.55:
        out["task_response"] = min(out["task_response"], 4.5)
    elif wcr < 0.80:
        out["task_response"] = min(out["task_response"], 5.0)
    elif wcr < 0.92:
        out["task_response"] = min(out["task_response"], 6.0)

    # Severe coherence disruption (frequent topic shifts / repetition alerts)
    if feats["coherence_alert_count"] >= 5.0:
        out["coherence_cohesion"] = min(out["coherence_cohesion"], 4.5)

    # Severe grammar error density (IELTS GRA Band 4-5 descriptors)
    err_rate = feats["error_rate_per_100_words"]
    if err_rate >= 7.0:
        out["grammatical_range"] = min(out["grammatical_range"], 4.0)
    elif err_rate >= 4.5:
        out["grammatical_range"] = min(out["grammatical_range"], 4.5)
    elif err_rate >= 3.0:
        out["grammatical_range"] = min(out["grammatical_range"], 5.5)

    # Minimal vocabulary range (near-zero academic vocabulary + low lexical diversity)
    if feats["academic_word_ratio"] < 0.01 and feats["mtld"] < 65.0:
        out["lexical_resource"] = min(out["lexical_resource"], 4.5)

    return out


def predict_band(
    lexical: LexicalResult,
    grammar: GrammarResult,
    syntax: SyntaxResult,
    coherence: CoherenceResult,
    task_response: TaskResponseResult,
    scoring_mode: str = "rule",
    essay_text: str | None = None,
) -> BandPredictionResult:
    """Predict IELTS band scores using rule-based rubric or 4-criterion trained ML models."""
    scores = predict_band_rule_based(lexical, grammar, syntax, coherence, task_response)
    ml_available = MODEL_PATH.exists()
    used_mode = "rule"
    model_version = "rule-v2"

    if scoring_mode == "ml" and ml_available:
        try:
            artifact = joblib.load(MODEL_PATH)
            feats = extract_features(lexical, grammar, syntax, coherence, task_response)
            feature_names = artifact.get("feature_names", FEATURE_NAMES) if isinstance(artifact, dict) else FEATURE_NAMES
            vec = np.asarray([[float(feats.get(name, 0.0)) for name in feature_names]], dtype=np.float64)

            if isinstance(artifact, dict) and artifact.get("uses_essay_embedding"):
                emb_dim = int(artifact.get("embedding_dim", 384))
                if essay_text and essay_text.strip():
                    embs, used_emb = encode_texts([essay_text], method="sbert")
                    if "sentence-bert" in used_emb and embs.shape[1] == emb_dim:
                        emb_vec = embs.astype(np.float64)
                    else:
                        emb_vec = np.zeros((1, emb_dim), dtype=np.float64)
                else:
                    emb_vec = np.zeros((1, emb_dim), dtype=np.float64)
                vec = np.hstack([vec, emb_vec])

            if isinstance(artifact, dict) and "criterion_models" in artifact:
                cmodels = artifact["criterion_models"]
                raw = {
                    crit: _predict_criterion_score(cmodels[crit], vec)
                    for crit in CRITERIA
                }
                raw = _apply_ml_guardrails(raw, feats)
                tr = round_ielts_band(raw["task_response"])
                cc = round_ielts_band(raw["coherence_cohesion"])
                lr = round_ielts_band(raw["lexical_resource"])
                gra = round_ielts_band(raw["grammatical_range"])
                overall = round_ielts_band((tr + cc + lr + gra) / 4.0)
                scores = CriterionScores(
                    task_response=tr,
                    coherence_cohesion=cc,
                    lexical_resource=lr,
                    grammatical_range=gra,
                    overall=overall,
                )
                model_version = str(artifact.get("model_version", "band-model-v2"))
                used_mode = "ml"
            else:
                model = artifact["model"] if isinstance(artifact, dict) else artifact
                pred_overall = round_ielts_band(float(model.predict(vec)[0]))
                scores = scores.model_copy(update={"overall": pred_overall})
                model_version = "band-model-v1-legacy"
                used_mode = "ml"
        except Exception:
            # shortcut: fall back cleanly to rule-based scoring if model artifact is incompatible or corrupt
            ml_available = False
            used_mode = "rule"

    summary = _build_summary_feedback(scores, lexical, grammar, syntax, coherence, task_response)
    return BandPredictionResult(
        scores=scores,
        scoring_mode=used_mode,
        model_version=model_version,
        ml_available=ml_available,
        summary_feedback=summary,
    )
