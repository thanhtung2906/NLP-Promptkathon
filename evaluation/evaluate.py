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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Ensure project root is on sys.path whether invoked from root or evaluation/.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.nlp.coherence import analyze_coherence
from backend.nlp.grammar import analyze_grammar
from backend.nlp.lexical import analyze_lexical
from backend.nlp.preprocess import preprocess_text
from backend.nlp.scoring import (
    FEATURE_NAMES,
    MODEL_PATH,
    extract_features,
    predict_band_rule_based,
    round_ielts_band,
)
from backend.nlp.syntax import analyze_syntax
from backend.nlp.task_response import analyze_task_response

RANDOM_STATE = 42
EVAL_DIR = Path(__file__).resolve().parent
ESSAYS_PATH = EVAL_DIR / "dataset" / "essays.json"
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


def _build_ml_estimators() -> dict[str, Any]:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "svr": make_pipeline(StandardScaler(), SVR(kernel="rbf")),
    }


def run_experiment_2_and_3(
    essays: list[dict[str, Any]],
    tfidf_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    primary_method = "tfidf" if tfidf_only else "sbert"

    feature_rows: list[list[float]] = []
    targets: list[float] = []
    groups: list[str] = []
    rule_preds: list[float] = []
    is_off_topic: list[bool] = []

    tfidf_sims: list[float] = []
    sbert_sims: list[float] = []
    sbert_used_label = "unavailable"

    for rec in essays:
        prep = preprocess_text(rec["essay"])
        lexical = analyze_lexical(prep)
        grammar = analyze_grammar(prep, use_languagetool=False)
        syntax = analyze_syntax(prep)

        coherence = analyze_coherence(prep, embedding_method=primary_method)
        task_primary = analyze_task_response(
            rec["prompt"], prep, task_type=rec["task_type"], embedding_method=primary_method
        )

        # Collect semantic relevance scores for Experiment 3.
        if primary_method == "tfidf":
            task_tfidf = task_primary
        else:
            task_tfidf = analyze_task_response(
                rec["prompt"], prep, task_type=rec["task_type"], embedding_method="tfidf"
            )
            sbert_sims.append(task_primary.prompt_essay_similarity)
            sbert_used_label = task_primary.embedding_method
        tfidf_sims.append(task_tfidf.prompt_essay_similarity)
        is_off_topic.append(bool(rec.get("is_off_topic", False)))

        # Features & rule-based prediction for Experiment 2.
        feats = extract_features(lexical, grammar, syntax, coherence, task_primary)
        feature_rows.append([float(feats.get(name, 0.0)) for name in FEATURE_NAMES])
        targets.append(float(rec["overall"]))
        groups.append(str(rec["author_id"]))

        rule_score = predict_band_rule_based(lexical, grammar, syntax, coherence, task_primary)
        rule_preds.append(rule_score.overall)

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    group_arr = np.asarray(groups)

    # Experiment 2: Writer-grouped CV (GroupKFold n_splits=4 on author_id).
    gkf = GroupKFold(n_splits=4)
    exp2_models: dict[str, dict[str, float]] = {
        "rule_based": _regression_metrics(y, np.asarray(rule_preds, dtype=np.float64))
    }

    oof_preds: dict[str, np.ndarray] = {
        name: np.zeros(len(y), dtype=np.float64) for name in _build_ml_estimators()
    }
    for train_idx, test_idx in gkf.split(X, y, group_arr):
        estimators = _build_ml_estimators()
        for name, est in estimators.items():
            est.fit(X[train_idx], y[train_idx])
            oof_preds[name][test_idx] = est.predict(X[test_idx])

    for name, preds in oof_preds.items():
        exp2_models[name] = _regression_metrics(y, preds)

    # Select best ML model by highest QWK, breaking ties by lowest RMSE.
    ml_names = ["linear_regression", "random_forest", "svr"]
    best_name = max(ml_names, key=lambda n: (exp2_models[n]["qwk"], -exp2_models[n]["rmse"]))
    best_estimator = _build_ml_estimators()[best_name]
    best_estimator.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_estimator,
            "feature_names": list(FEATURE_NAMES),
            "model_name": best_name,
            "cv_metrics": exp2_models[best_name],
            "cv_scheme": "GroupKFold(n_splits=4, group=author_id)",
        },
        MODEL_PATH,
    )

    exp2_result = {
        "dataset_size": len(essays),
        "unique_authors": len(set(groups)),
        "cv_scheme": "GroupKFold(n_splits=4, group=author_id)",
        "models": exp2_models,
        "best_ml_model": best_name,
        "saved_model_path": str(MODEL_PATH),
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

    return exp2_result, exp3_result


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

    print("\n## Experiment 2: IELTS Band Prediction (GroupKFold on `author_id`, n_splits=4)\n")
    print("| Method | MAE | RMSE | QWK |")
    print("|---|---:|---:|---:|")
    for name, m in results["experiment_2_band_prediction"]["models"].items():
        marker = " **(best ML)**" if name == results["experiment_2_band_prediction"]["best_ml_model"] else ""
        print(f"| `{name}`{marker} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['qwk']:.4f} |")
    print(f"\nSaved best ML model to: `{results['experiment_2_band_prediction']['saved_model_path']}`")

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IELTS Writing Analyzer evaluation benchmark.")
    parser.add_argument(
        "--tfidf-only",
        action="store_true",
        help="Skip Sentence-BERT and run with TF-IDF embeddings only (fast offline mode).",
    )
    args = parser.parse_args()

    essays = json.loads(ESSAYS_PATH.read_text(encoding="utf-8"))
    grammar_records = json.loads(GRAMMAR_PATH.read_text(encoding="utf-8"))

    exp1 = run_experiment_1_grammar(grammar_records)
    exp2, exp3 = run_experiment_2_and_3(essays, tfidf_only=args.tfidf_only)

    results = {
        "random_state": RANDOM_STATE,
        "experiment_1_grammar": exp1,
        "experiment_2_band_prediction": exp2,
        "experiment_3_semantic_relevance": exp3,
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_markdown_summary(results)
    print(f"\nStructured metrics saved to: `{RESULTS_PATH}`")


if __name__ == "__main__":
    main()
