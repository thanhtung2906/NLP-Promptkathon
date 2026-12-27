"""Reproducible evaluation & benchmarking script for IELTS Writing Analyzer.

Runs 3 quantitative experiments:
  1. Grammar Detection: Custom Rule-based (spaCy + deps) vs Simple Regex Baseline
  2. Band Prediction: Rule-based vs LinearRegression vs RandomForest vs SVR (GroupKFold on author_id)
  3. Semantic Relevance: TF-IDF Cosine vs Sentence-BERT Cosine (on-topic vs off-topic separation)

Saves structured metrics to evaluation/results.json and trains/saves the best ML
band prediction model to backend/data/band_model.joblib.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

# Ensure project root is on sys.path whether invoked from root or evaluation/.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.nlp.coherence import analyze_coherence, encode_texts
from backend.nlp.grammar import analyze_grammar
from backend.nlp.lexical import analyze_lexical
from backend.nlp.preprocess import preprocess_text
from backend.nlp.scoring import (
    CRITERIA,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    MODEL_PATH,
    build_ml_estimators,
    extract_features,
    predict_band_rule_based,
    round_ielts_band,
    train_criterion_models,
)
from backend.nlp.syntax import analyze_syntax
from backend.nlp.task_response import analyze_task_response

RANDOM_STATE = 42
EVAL_DIR = Path(__file__).resolve().parent
ESSAYS_PATH = EVAL_DIR / "dataset" / "essays.json"
REAL_ESSAYS_PATH = EVAL_DIR / "dataset" / "real_ielts_essays.json"
GRAMMAR_PATH = EVAL_DIR / "dataset" / "grammar_benchmark.json"
RESULTS_PATH = EVAL_DIR / "results.json"

ALL_GRAMMAR_CATEGORIES = [
    "subject_verb_agreement",
    "article_error",
    "tense_error",
    "singular_plural_error",
    "preposition_error",
    "word_order_error",
    "sentence_structure_error",
    "punctuation_error",
]

# Simple regex baseline covering surface-level mistakes without POS/dependency parsing.
_SIMPLE_REGEX_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("subject_verb_agreement", re.compile(r"\b(?:he|she|it|everyone|student)\s+(?:are|have|do)\b|\bmany\s+\w+\s+is\b", re.I)),
    ("article_error", re.compile(r"\b(?:a\s+[aeiou]\w+|an\s+[bcdfghjklmnpqrstvwxyz]\w+|the\s+a|a\s+the)\b", re.I)),
    ("tense_error", re.compile(r"\b(?:can|will|should|must|could|would)\s+\w+s\b|\bdid\s+not\s+(?:went|found|saw|made)\b", re.I)),
    ("singular_plural_error", re.compile(r"\bone\s+of\s+the\s+[a-z]+[^s\s.,;]\b|\bevery\s+\w+s\b", re.I)),
    ("preposition_error", re.compile(r"\b(?:discuss\s+about|depend(?:s|ed)?\s+in|interested\s+on|good\s+in)\b", re.I)),
    ("word_order_error", re.compile(r"\b([a-z]+)\s+\1\b|\bvery\s+much\s+\w+\b", re.I)),
    ("punctuation_error", re.compile(r" +[,.;:!?]|\.\.|,,")),
]


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _simple_regex_detect(sentence: str) -> set[str]:
    hits: set[str] = set()
    for category, pat in _SIMPLE_REGEX_RULES:
        if pat.search(sentence):
            hits.add(category)
    return hits


def _evaluate_grammar_system(
    records: list[dict[str, Any]],
    predictor,
) -> dict[str, Any]:
    tp_total = fp_total = fn_total = 0
    clean_total = clean_fp = 0
    per_cat: dict[str, dict[str, int]] = {
        cat: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for cat in ALL_GRAMMAR_CATEGORIES
    }

    for rec in records:
        expected = set(rec["expected_categories"])
        predicted = set(predictor(rec["sentence"]))

        if not expected:
            clean_total += 1
            if predicted:
                clean_fp += 1

        for cat in ALL_GRAMMAR_CATEGORIES:
            in_exp = cat in expected
            in_pred = cat in predicted
            if in_exp and in_pred:
                per_cat[cat]["tp"] += 1
                tp_total += 1
            elif not in_exp and in_pred:
                per_cat[cat]["fp"] += 1
                fp_total += 1
            elif in_exp and not in_pred:
                per_cat[cat]["fn"] += 1
                fn_total += 1
            else:
                per_cat[cat]["tn"] += 1

    precision = _safe_div(tp_total, tp_total + fp_total)
    recall = _safe_div(tp_total, tp_total + fn_total)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fpr_clean = _safe_div(clean_fp, clean_total)

    per_category_metrics: dict[str, dict[str, Any]] = {}
    for cat, c in per_cat.items():
        p = _safe_div(c["tp"], c["tp"] + c["fp"])
        r = _safe_div(c["tp"], c["tp"] + c["fn"])
        f = _safe_div(2 * p * r, p + r)
        acc = _safe_div(c["tp"] + c["tn"], c["tp"] + c["tn"] + c["fp"] + c["fn"])
        per_category_metrics[cat] = {
            **c,
            "precision": p,
            "recall": r,
            "f1": f,
            "accuracy": acc,
        }

    return {
        "micro": {
            "tp": tp_total,
            "fp": fp_total,
            "fn": fn_total,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "clean_sentences": clean_total,
            "clean_false_positives": clean_fp,
            "clean_fpr": fpr_clean,
        },
        "per_category": per_category_metrics,
    }


def run_experiment_1_grammar(grammar_records: list[dict[str, Any]]) -> dict[str, Any]:
    def rule_based_predict(sent: str) -> set[str]:
        prep = preprocess_text(sent)
        res = analyze_grammar(prep, use_languagetool=False)
        return set(res.errors_by_category.keys())

    custom_metrics = _evaluate_grammar_system(grammar_records, rule_based_predict)
    regex_metrics = _evaluate_grammar_system(grammar_records, _simple_regex_detect)
    return {
        "dataset_size": len(grammar_records),
        "custom_rule_based": custom_metrics,
        "simple_regex_baseline": regex_metrics,
    }


def _to_half_band_bins(scores: np.ndarray | list[float]) -> np.ndarray:
    """Convert IELTS scores (e.g., 6.5) to integer half-band bins (e.g., 13) for QWK."""
    return np.asarray([int(round(round_ielts_band(float(s)) * 2.0)) for s in scores], dtype=int)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred_rounded = np.asarray([round_ielts_band(float(v)) for v in y_pred], dtype=np.float64)
    mae = float(mean_absolute_error(y_true, y_pred_rounded))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred_rounded)))
    qwk = float(cohen_kappa_score(_to_half_band_bins(y_true), _to_half_band_bins(y_pred_rounded), weights="quadratic"))
    if math.isnan(qwk):
        qwk = 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "qwk": round(qwk, 4),
    }


def _aggregate_overall(crit_preds: dict[str, np.ndarray]) -> np.ndarray:
    """Aggregate 4 criterion predictions into Overall Band using official IELTS 0.5 rounding."""
    n = len(next(iter(crit_preds.values())))
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mean_score = sum(round_ielts_band(float(crit_preds[c][i])) for c in CRITERIA) / 4.0
        out[i] = round_ielts_band(mean_score)
    return out


def _evaluate_four_criteria_cv(
    X: np.ndarray,
    y_crit: dict[str, np.ndarray],
    y_overall: np.ndarray,
    groups: np.ndarray,
    estimator_name: str,
    n_splits: int = 4,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Run GroupKFold CV predicting all 4 criteria independently, then aggregating Overall."""
    gkf = GroupKFold(n_splits=n_splits)
    oof_crit = {c: np.zeros(len(y_overall), dtype=np.float64) for c in CRITERIA}
    for train_idx, test_idx in gkf.split(X, y_overall, groups):
        for c in CRITERIA:
            est = build_ml_estimators(random_state=RANDOM_STATE)[estimator_name]
            est.fit(X[train_idx], y_crit[c][train_idx])
            oof_crit[c][test_idx] = est.predict(X[test_idx])

    per_crit_metrics = {c: _regression_metrics(y_crit[c], oof_crit[c]) for c in CRITERIA}
    overall_preds = _aggregate_overall(oof_crit)
    overall_metrics = _regression_metrics(y_overall, overall_preds)
    return overall_metrics, per_crit_metrics


def _run_nested_group_cv(
    X: np.ndarray,
    y_crit: dict[str, np.ndarray],
    y_overall: np.ndarray,
    groups: np.ndarray,
    candidate_names: list[str],
) -> dict[str, Any]:
    """Nested GroupKFold (outer=4, inner=3) so model selection stays inside the training fold."""
    outer = GroupKFold(n_splits=4)
    oof_crit = {c: np.zeros(len(y_overall), dtype=np.float64) for c in CRITERIA}
    selected_per_fold: list[str] = []

    for train_idx, test_idx in outer.split(X, y_overall, groups):
        X_tr, g_tr, y_ov_tr = X[train_idx], groups[train_idx], y_overall[train_idx]
        y_c_tr = {c: y_crit[c][train_idx] for c in CRITERIA}
        best_cand = candidate_names[0]
        best_key = (-999.0, -999.0)
        for cand in candidate_names:
            ov_m, _ = _evaluate_four_criteria_cv(X_tr, y_c_tr, y_ov_tr, g_tr, cand, n_splits=3)
            key = (ov_m["qwk"], -ov_m["rmse"])
            if key > best_key:
                best_key = key
                best_cand = cand
        selected_per_fold.append(best_cand)
        for c in CRITERIA:
            est = build_ml_estimators(random_state=RANDOM_STATE)[best_cand]
            est.fit(X_tr, y_c_tr[c])
            oof_crit[c][test_idx] = est.predict(X[test_idx])

    return {
        "scheme": "Nested GroupKFold (outer=4, inner=3, group=author_id)",
        "selected_models_per_fold": selected_per_fold,
        "overall": _regression_metrics(y_overall, _aggregate_overall(oof_crit)),
        "per_criterion": {c: _regression_metrics(y_crit[c], oof_crit[c]) for c in CRITERIA},
    }


def run_experiment_2_3_4(
    essays: list[dict[str, Any]],
    tfidf_only: bool = False,
    save_model: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    primary_method = "tfidf" if tfidf_only else "sbert"

    feature_rows_primary: list[list[float]] = []
    feature_rows_tfidf: list[list[float]] = []
    y_overall_list: list[float] = []
    y_crit_lists: dict[str, list[float]] = {c: [] for c in CRITERIA}
    groups: list[str] = []
    rule_overall_preds: list[float] = []
    rule_crit_preds: dict[str, list[float]] = {c: [] for c in CRITERIA}
    is_off_topic: list[bool] = []

    tfidf_sims: list[float] = []
    sbert_sims: list[float] = []
    sbert_used_label = "unavailable"

    for rec in essays:
        prep = preprocess_text(rec["essay"])
        lexical = analyze_lexical(prep)
        grammar = analyze_grammar(prep, use_languagetool=False)
        syntax = analyze_syntax(prep)

        coherence_primary = analyze_coherence(prep, embedding_method=primary_method)
        task_primary = analyze_task_response(
            rec["prompt"], prep, task_type=rec["task_type"], embedding_method=primary_method
        )

        if primary_method == "tfidf":
            coherence_tfidf = coherence_primary
            task_tfidf = task_primary
        else:
            coherence_tfidf = analyze_coherence(prep, embedding_method="tfidf")
            task_tfidf = analyze_task_response(
                rec["prompt"], prep, task_type=rec["task_type"], embedding_method="tfidf"
            )
            sbert_sims.append(task_primary.prompt_essay_similarity)
            sbert_used_label = task_primary.embedding_method
        tfidf_sims.append(task_tfidf.prompt_essay_similarity)
        is_off_topic.append(bool(rec.get("is_off_topic", False)))

        feats_primary = extract_features(lexical, grammar, syntax, coherence_primary, task_primary)
        feats_tfidf = extract_features(lexical, grammar, syntax, coherence_tfidf, task_tfidf)
        feature_rows_primary.append([float(feats_primary[name]) for name in FEATURE_NAMES])
        feature_rows_tfidf.append([float(feats_tfidf[name]) for name in FEATURE_NAMES])

        y_overall_list.append(float(rec["overall"]))
        for c in CRITERIA:
            y_crit_lists[c].append(float(rec[c]))
        groups.append(str(rec["author_id"]))

        rule_score = predict_band_rule_based(lexical, grammar, syntax, coherence_primary, task_primary)
        rule_overall_preds.append(rule_score.overall)
        for c in CRITERIA:
            rule_crit_preds[c].append(float(getattr(rule_score, c)))

    X = np.asarray(feature_rows_primary, dtype=np.float64)
    X_tfidf = np.asarray(feature_rows_tfidf, dtype=np.float64)
    y_overall = np.asarray(y_overall_list, dtype=np.float64)
    y_crit = {c: np.asarray(y_crit_lists[c], dtype=np.float64) for c in CRITERIA}
    group_arr = np.asarray(groups)

    # Batch-encode full essays with Sentence-BERT for Hybrid Fusion (47 NLP features + 384-d SBERT)
    essay_texts = [rec["essay"] for rec in essays]
    X_hybrid: np.ndarray | None = None
    emb_dim = 0
    if not tfidf_only:
        essay_embs, emb_label = encode_texts(essay_texts, method="sbert")
        if "sentence-bert" in emb_label and essay_embs.ndim == 2 and essay_embs.shape[0] == len(essays):
            emb_dim = int(essay_embs.shape[1])
            X_hybrid = np.hstack([X, essay_embs.astype(np.float64)])

    # Experiment 2: 4-Criterion Prediction + Overall Aggregation (GroupKFold n_splits=4).
    exp2_models: dict[str, dict[str, float]] = {
        "rule_based": _regression_metrics(y_overall, np.asarray(rule_overall_preds, dtype=np.float64))
    }
    per_criterion_by_model: dict[str, dict[str, dict[str, float]]] = {
        "rule_based": {
            c: _regression_metrics(y_crit[c], np.asarray(rule_crit_preds[c], dtype=np.float64))
            for c in CRITERIA
        }
    }

    ml_names = list(build_ml_estimators(random_state=RANDOM_STATE).keys())
    for name in ml_names:
        ov_m, crit_m = _evaluate_four_criteria_cv(X, y_crit, y_overall, group_arr, name, n_splits=4)
        exp2_models[name] = ov_m
        per_criterion_by_model[name] = crit_m

    # Evaluate Hybrid Fusion models (47 NLP features + 384-d SBERT essay embedding)
    hybrid_candidates: list[str] = []
    hybrid_specs: dict[str, Any] = {}
    if X_hybrid is not None:
        from sklearn.linear_model import Ridge as _Ridge
        from sklearn.pipeline import make_pipeline as _pipe
        from sklearn.preprocessing import StandardScaler as _Scaler
        from sklearn.svm import SVR as _SVR

        def _eval_custom_hybrid(factory):
            gkf = GroupKFold(n_splits=4)
            oof_c = {c: np.zeros(len(y_overall), dtype=np.float64) for c in CRITERIA}
            for tr_i, te_i in gkf.split(X_hybrid, y_overall, group_arr):
                for c in CRITERIA:
                    m = factory()
                    m.fit(X_hybrid[tr_i], y_crit[c][tr_i])
                    oof_c[c][te_i] = m.predict(X_hybrid[te_i])
            return _regression_metrics(y_overall, _aggregate_overall(oof_c)), {
                c: _regression_metrics(y_crit[c], oof_c[c]) for c in CRITERIA
            }

        hybrid_specs = {
            "ridge_hybrid": lambda: _pipe(_Scaler(), _Ridge(alpha=150.0)),
            "svr_hybrid": lambda: _pipe(_Scaler(), _SVR(kernel="rbf", C=2.0)),
        }
        for hname, hfactory in hybrid_specs.items():
            ov_m, crit_m = _eval_custom_hybrid(hfactory)
            exp2_models[hname] = ov_m
            per_criterion_by_model[hname] = crit_m
            hybrid_candidates.append(hname)

    # Unbiased Nested GroupKFold CV (selection strictly inside training fold)
    nested_cands = ["ridge", "svr", "random_forest"]
    nested_cv = _run_nested_group_cv(X, y_crit, y_overall, group_arr, nested_cands)

    # Select best ML model across 47-feature AND 431-feature Hybrid candidates
    all_ml_names = ml_names + hybrid_candidates
    best_name = max(all_ml_names, key=lambda n: (exp2_models[n]["qwk"], -exp2_models[n]["rmse"]))
    uses_hybrid = best_name in hybrid_specs and X_hybrid is not None
    model_version = (
        f"band-model-v4-hybrid{len(essays)}"
        if uses_hybrid
        else (f"band-model-v3-real{len(essays)}" if len(essays) >= 100 else "band-model-v2")
    )

    if save_model:
        if uses_hybrid:
            criterion_models = {}
            for c in CRITERIA:
                m = hybrid_specs[best_name]()
                m.fit(X_hybrid, y_crit[c])
                criterion_models[c] = m
        else:
            criterion_models = train_criterion_models(X, y_crit, estimator_name=best_name, random_state=RANDOM_STATE)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "criterion_models": criterion_models,
                "feature_names": list(FEATURE_NAMES),
                "uses_essay_embedding": uses_hybrid,
                "embedding_dim": emb_dim if uses_hybrid else 0,
                "model_name": best_name,
                "model_version": model_version,
                "training_size": len(essays),
                "cv_metrics": exp2_models[best_name],
                "per_criterion_cv": per_criterion_by_model[best_name],
                "nested_cv": nested_cv,
                "cv_scheme": "GroupKFold(n_splits=4, group=prompt_or_author)",
            },
            MODEL_PATH,
        )

    exp2_result = {
        "dataset_size": len(essays),
        "unique_groups": len(set(groups)),
        "feature_count": len(FEATURE_NAMES) + (emb_dim if uses_hybrid else 0),
        "handcrafted_feature_count": len(FEATURE_NAMES),
        "uses_essay_embedding": uses_hybrid,
        "cv_scheme": "GroupKFold(n_splits=4, group=prompt_or_author)",
        "aggregation": "Independent 4-criterion prediction -> IELTS 0.5 rounded mean",
        "models": exp2_models,
        "per_criterion": per_criterion_by_model,
        "nested_cv": nested_cv,
        "best_ml_model": best_name,
        "model_version": model_version,
        "saved_model_path": str(MODEL_PATH),
    }

    # Experiment 4: Ablation Study (A-F on handcrafted/SBERT similarity + G on Hybrid 384-d SBERT)
    ablation_est = best_name if best_name in ml_names else "ridge"
    feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    ablation_configs: list[tuple[str, str, list[str], np.ndarray]] = [
        ("A", "Lexical only", list(FEATURE_GROUPS["lexical"]), X_tfidf),
        ("B", "Lexical + Grammar", list(FEATURE_GROUPS["lexical"] + FEATURE_GROUPS["grammar"]), X_tfidf),
        (
            "C",
            "Lexical + Grammar + Syntax (T-unit/Clause)",
            list(FEATURE_GROUPS["lexical"] + FEATURE_GROUPS["grammar"] + FEATURE_GROUPS["syntax"]),
            X_tfidf,
        ),
        (
            "D",
            "C + Coherence (TF-IDF)",
            list(
                FEATURE_GROUPS["lexical"]
                + FEATURE_GROUPS["grammar"]
                + FEATURE_GROUPS["syntax"]
                + FEATURE_GROUPS["coherence"]
            ),
            X_tfidf,
        ),
        ("E", "D + Task Response (TF-IDF)", list(FEATURE_NAMES), X_tfidf),
        ("F", "Full NLP + SBERT Similarity", list(FEATURE_NAMES), X),
    ]
    ablation_results: list[dict[str, Any]] = []
    for code, desc, cols, mat in ablation_configs:
        col_indices = [feat_idx[c] for c in cols]
        ov_m, _ = _evaluate_four_criteria_cv(
            mat[:, col_indices], y_crit, y_overall, group_arr, ablation_est, n_splits=4
        )
        ablation_results.append(
            {
                "config": code,
                "components": desc,
                "feature_count": len(cols),
                **ov_m,
            }
        )
    if uses_hybrid:
        ablation_results.append(
            {
                "config": "G",
                "components": f"Full Hybrid + 384-d SBERT Embedding ({best_name})",
                "feature_count": len(FEATURE_NAMES) + emb_dim,
                **exp2_models[best_name],
            }
        )
    exp4_result = {
        "estimator": ablation_est,
        "cv_scheme": "GroupKFold(n_splits=4, group=prompt_or_author)",
        "stages": ablation_results,
    }

    # Experiment 3: On-topic vs off-topic separation.
    def _summarize_similarity(sims: list[float], off_flags: list[bool], threshold: float = 0.30) -> dict[str, Any]:
        on_scores = [s for s, off in zip(sims, off_flags) if not off]
        off_scores = [s for s, off in zip(sims, off_flags) if off]
        mean_on = round(float(np.mean(on_scores)), 4) if on_scores else 0.0
        mean_off = round(float(np.mean(off_scores)), 4) if off_scores else 0.0
        correct = sum(1 for s, off in zip(sims, off_flags) if (s < threshold) == off)
        return {
            "mean_on_topic": mean_on,
            "mean_off_topic": mean_off,
            "separation_margin": round(mean_on - mean_off, 4),
            "threshold": threshold,
            "accuracy": _safe_div(correct, len(sims)),
            "on_topic_count": len(on_scores),
            "off_topic_count": len(off_scores),
        }

    exp3_result: dict[str, Any] = {
        "tfidf_cosine": _summarize_similarity(tfidf_sims, is_off_topic),
    }
    if not tfidf_only and sbert_sims and "sentence-bert" in sbert_used_label:
        exp3_result["sbert_cosine"] = {
            "model": sbert_used_label,
            **_summarize_similarity(sbert_sims, is_off_topic),
        }
    else:
        exp3_result["sbert_cosine"] = {
            "skipped": True,
            "reason": "--tfidf-only flag set" if tfidf_only else f"SBERT unavailable (fallback used: {sbert_used_label})",
        }

    return exp2_result, exp3_result, exp4_result


def _print_markdown_summary(results: dict[str, Any]) -> None:
    print("\n## Experiment 1: Grammar Detection (Custom Rule-based vs Simple Regex Baseline)\n")
    print("| System | TP | FP | FN | Precision | Recall | F1 | Clean FPR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in [("Custom Rule-based", "custom_rule_based"), ("Simple Regex Baseline", "simple_regex_baseline")]:
        m = results["experiment_1_grammar"][key]["micro"]
        print(
            f"| {label} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['clean_fpr']:.4f} |"
        )

    print("\n### Per-Category Accuracy (Custom Rule-based)\n")
    print("| Category | TP | FP | FN | Precision | Recall | F1 | Accuracy |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cat, c in results["experiment_1_grammar"]["custom_rule_based"]["per_category"].items():
        print(
            f"| `{cat}` | {c['tp']} | {c['fp']} | {c['fn']} | "
            f"{c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['accuracy']:.4f} |"
        )

    print(
        f"\n## Experiment 2: 4-Criterion IELTS Band Prediction "
        f"(GroupKFold on `author_id`, n_splits=4, {results['experiment_2_band_prediction']['feature_count']} features)\n"
    )
    print("| Method | Overall MAE | Overall RMSE | Overall QWK |")
    print("|---|---:|---:|---:|")
    best_ml = results["experiment_2_band_prediction"]["best_ml_model"]
    for name, m in results["experiment_2_band_prediction"]["models"].items():
        marker = " **(best ML)**" if name == best_ml else ""
        print(f"| `{name}`{marker} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['qwk']:.4f} |")

    print(f"\n### Per-Criterion CV Metrics (`{best_ml}`)\n")
    print("| Criterion | MAE | RMSE | QWK |")
    print("|---|---:|---:|---:|")
    for c, m in results["experiment_2_band_prediction"]["per_criterion"][best_ml].items():
        print(f"| `{c}` | {m['mae']:.4f} | {m['rmse']:.4f} | {m['qwk']:.4f} |")

    ncv = results["experiment_2_band_prediction"]["nested_cv"]
    print(
        f"\n**Unbiased Nested GroupKFold CV ({ncv['scheme']}):** "
        f"MAE={ncv['overall']['mae']:.4f}, RMSE={ncv['overall']['rmse']:.4f}, QWK={ncv['overall']['qwk']:.4f} "
        f"(fold winners: {ncv['selected_models_per_fold']})"
    )
    print(f"Saved 4-criterion ML artifact (`band-model-v2`) to: `{results['experiment_2_band_prediction']['saved_model_path']}`")

    print("\n## Experiment 3: Semantic Relevance (On-topic vs Off-topic Separation)\n")
    print("| Method | Mean On-Topic | Mean Off-Topic | Margin (On - Off) | Accuracy (@0.30) |")
    print("|---|---:|---:|---:|---:|")
    tf = results["experiment_3_semantic_relevance"]["tfidf_cosine"]
    print(
        f"| TF-IDF Cosine | {tf['mean_on_topic']:.4f} | {tf['mean_off_topic']:.4f} | "
        f"{tf['separation_margin']:.4f} | {tf['accuracy']:.4f} |"
    )
    sb = results["experiment_3_semantic_relevance"]["sbert_cosine"]
    if sb.get("skipped"):
        print(f"| Sentence-BERT Cosine | _skipped_ | _skipped_ | _skipped_ | _{sb['reason']}_ |")
    else:
        print(
            f"| Sentence-BERT Cosine | {sb['mean_on_topic']:.4f} | {sb['mean_off_topic']:.4f} | "
            f"{sb['separation_margin']:.4f} | {sb['accuracy']:.4f} |"
        )

    print(f"\n## Experiment 4: 6-Stage Ablation Study (`{results['experiment_4_ablation']['estimator']}`)\n")
    print("| Config | Components | Features | MAE | RMSE | QWK |")
    print("|---|---|---:|---:|---:|---:|")
    for st in results["experiment_4_ablation"]["stages"]:
        print(
            f"| {st['config']} | {st['components']} | {st['feature_count']} | "
            f"{st['mae']:.4f} | {st['rmse']:.4f} | {st['qwk']:.4f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IELTS Writing Analyzer evaluation benchmark.")
    parser.add_argument(
        "--tfidf-only",
        action="store_true",
        help="Skip Sentence-BERT and run with TF-IDF embeddings only (fast offline mode).",
    )
    parser.add_argument(
        "--dataset",
        choices=("real", "synthetic"),
        default="real" if REAL_ESSAYS_PATH.exists() else "synthetic",
        help="Choose real HuggingFace IELTS dataset (405 essays) or synthetic benchmark (24 essays).",
    )
    args = parser.parse_args()

    essays_file = REAL_ESSAYS_PATH if args.dataset == "real" else ESSAYS_PATH
    essays = json.loads(essays_file.read_text(encoding="utf-8"))
    synthetic_essays = json.loads(ESSAYS_PATH.read_text(encoding="utf-8"))
    grammar_records = json.loads(GRAMMAR_PATH.read_text(encoding="utf-8"))

    print(f"Running Band Prediction & Ablation on {args.dataset} dataset: {essays_file.name} ({len(essays)} essays)")
    exp1 = run_experiment_1_grammar(grammar_records)
    exp2, exp3_main, exp4 = run_experiment_2_3_4(essays, tfidf_only=args.tfidf_only, save_model=True)
    if args.dataset == "real":
        _, exp3, _ = run_experiment_2_3_4(synthetic_essays, tfidf_only=args.tfidf_only, save_model=False)
    else:
        exp3 = exp3_main

    results = {
        "random_state": RANDOM_STATE,
        "dataset_mode": args.dataset,
        "dataset_file": essays_file.name,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "experiment_1_grammar": exp1,
        "experiment_2_band_prediction": exp2,
        "experiment_3_semantic_relevance": exp3,
        "experiment_4_ablation": exp4,
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_markdown_summary(results)
    print(f"\nStructured metrics saved to: `{RESULTS_PATH}`")


if __name__ == "__main__":
    main()
