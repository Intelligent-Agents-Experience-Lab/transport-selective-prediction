from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from .calibration import clip_probabilities, logits


def _safe_metric(function, *args) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(function(*args))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def calibration_intercept_slope(outcomes, probabilities) -> tuple[float, float]:
    y = np.asarray(outcomes, dtype=float)
    scores = logits(probabilities)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    design = np.column_stack([np.ones_like(scores), scores])
    parameters = np.array([0.0, 1.0], dtype=float)
    identity = np.eye(2) * 1e-10
    for _ in range(100):
        linear = np.clip(design @ parameters, -40, 40)
        fitted = 1 / (1 + np.exp(-linear))
        weights = np.maximum(fitted * (1 - fitted), 1e-10)
        information = design.T @ (weights[:, None] * design) + identity
        score = design.T @ (y - fitted)
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(information, score, rcond=None)[0]
        parameters += step
        if not np.all(np.isfinite(parameters)):
            return float("nan"), float("nan")
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(parameters[0]), float(parameters[1])


def expected_calibration_error(outcomes, probabilities, bins: int = 10) -> float:
    frame = pd.DataFrame({"outcome": outcomes, "probability": probabilities})
    unique = int(frame["probability"].nunique())
    if unique < 2:
        return abs(float(frame["outcome"].mean() - frame["probability"].mean()))
    groups = pd.qcut(frame["probability"], q=min(bins, unique), duplicates="drop")
    grouped = frame.groupby(groups, observed=True)
    weights = grouped.size() / len(frame)
    differences = (grouped["outcome"].mean() - grouped["probability"].mean()).abs()
    return float((weights * differences).sum())


def aurc(outcomes, probabilities) -> float:
    y = np.asarray(outcomes)
    probs = np.asarray(probabilities)
    predictions = (probs >= 0.5).astype(int)
    confidences = np.maximum(probs, 1 - probs)
    order = np.argsort(-confidences, kind="stable")
    errors = (predictions[order] != y[order]).astype(float)
    return float(np.mean(np.cumsum(errors) / np.arange(1, len(errors) + 1)))


def probability_metrics(outcomes, probabilities, ece_bins: int = 10) -> dict[str, float]:
    y = np.asarray(outcomes)
    probs = clip_probabilities(probabilities)
    predictions = (probs >= 0.5).astype(int)
    intercept, slope = calibration_intercept_slope(y, probs)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "n": float(len(y)),
        "prevalence": float(np.mean(y)),
        "auroc": _safe_metric(roc_auc_score, y, probs),
        "auprc": _safe_metric(average_precision_score, y, probs),
        "accuracy": float(accuracy_score(y, predictions)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "ppv": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "npv": float(tn / (tn + fn)) if tn + fn else float("nan"),
        "brier": float(brier_score_loss(y, probs)),
        "log_loss": float(log_loss(y, probs, labels=[0, 1])),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ece_quantile_10": expected_calibration_error(y, probs, ece_bins),
        "aurc": aurc(y, probs),
    }


def selective_metrics(outcomes, probabilities, accepted) -> dict[str, float]:
    y = np.asarray(outcomes)
    probs = np.asarray(probabilities)
    mask = np.asarray(accepted, dtype=bool)
    predictions = (probs >= 0.5).astype(int)
    coverage = float(np.mean(mask))
    if not np.any(mask):
        return {
            "coverage": coverage,
            "selective_risk": float("nan"),
            "accepted_false_negative_rate": float("nan"),
            "error_detection_recall": float("nan"),
            "accepted_brier": float("nan"),
        }
    accepted_errors = predictions[mask] != y[mask]
    accepted_positive = y[mask] == 1
    false_negatives = np.sum((predictions[mask] == 0) & accepted_positive)
    all_errors = predictions != y
    deferred_errors = np.sum(all_errors & ~mask)
    return {
        "coverage": coverage,
        "selective_risk": float(np.mean(accepted_errors)),
        "accepted_false_negative_rate": (
            float(false_negatives / np.sum(accepted_positive))
            if np.sum(accepted_positive)
            else float("nan")
        ),
        "error_detection_recall": (
            float(deferred_errors / np.sum(all_errors))
            if np.sum(all_errors)
            else float("nan")
        ),
        "accepted_brier": float(brier_score_loss(y[mask], probs[mask])),
    }


def calibration_curve_frame(
    outcomes, probabilities, *, bins: int = 10
) -> pd.DataFrame:
    frame = pd.DataFrame({"outcome": outcomes, "probability": probabilities})
    unique = int(frame["probability"].nunique())
    if unique < 2:
        frame["bin"] = 0
    else:
        frame["bin"] = pd.qcut(
            frame["probability"],
            q=min(bins, unique),
            labels=False,
            duplicates="drop",
        )
    return (
        frame.groupby("bin", observed=True)
        .agg(
            n=("outcome", "size"),
            mean_probability=("probability", "mean"),
            observed_fraction=("outcome", "mean"),
        )
        .reset_index()
    )


def metric_records(
    *,
    experiment_id: str,
    target_cohort: str,
    seed: int,
    calibration: str,
    policy_kind: str,
    policy_target: float | None,
    subgroup: str,
    metrics: dict[str, Any],
    failure_reason: str | None = None,
) -> list[dict[str, Any]]:
    records = []
    for metric, estimate in metrics.items():
        numeric = float(estimate) if estimate is not None else float("nan")
        records.append(
            {
                "experiment_id": experiment_id,
                "target_cohort": target_cohort,
                "seed": seed,
                "calibration": calibration,
                "policy_kind": policy_kind,
                "policy_target": policy_target,
                "subgroup": subgroup,
                "metric": metric,
                "estimate": numeric,
                "status": "ok" if np.isfinite(numeric) else "undefined",
                "failure_reason": failure_reason,
            }
        )
    return records

