"""
Standard Evaluation Metrics for Speech Anti-Spoofing and Audio Deepfake Detection:
- Equal Error Rate (EER)
- Minimum Normalized Tandem Detection Cost Function (min t-DCF)
- Macro F1-Score at EER operating point
"""
from typing import Dict, Optional, Tuple
import numpy as np


def compute_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]
    sorted_scores = all_scores[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0.0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1.0), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(sorted_scores[0] - 1e-6), sorted_scores))
    return frr, far, thresholds


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> Tuple[float, float]:
    frr, far, thresholds = compute_det_curve(
        np.asarray(bonafide_scores, dtype=np.float64),
        np.asarray(spoof_scores, dtype=np.float64),
    )
    min_idx = int(np.argmin(np.abs(frr - far)))
    eer = float(0.5 * (frr[min_idx] + far[min_idx]))
    return eer, float(thresholds[min_idx])


def compute_min_tdcf(
    bonafide_scores: np.ndarray,
    spoof_scores: np.ndarray,
    p_tar: float = 0.9405,
    p_non: float = 0.0095,
    p_spoof: float = 0.0500,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    c_fa_spoof: float = 10.0,
    asv_miss: float = 0.05,
    asv_fa: float = 0.01,
    asv_fa_spoof: float = 0.30,
) -> float:
    frr_cm, far_cm, _ = compute_det_curve(
        np.asarray(bonafide_scores, dtype=np.float64),
        np.asarray(spoof_scores, dtype=np.float64),
    )
    c1 = p_tar * (c_miss - c_miss * asv_miss) - p_non * c_fa * asv_fa
    c2 = c_fa_spoof * p_spoof * (1.0 - asv_fa_spoof)
    tdcf = (c1 * frr_cm + c2 * far_cm) / min(c1, c2)
    return float(np.min(tdcf))


def evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Optional[np.ndarray] = None,
) -> Dict:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    bon = scores[labels == 1]
    spf = scores[labels == 0]
    eer, thr = compute_eer(bon, spf)
    mtdcf = compute_min_tdcf(bon, spf)

    preds = (scores > thr).astype(np.int64)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)

    out = {
        "eer_pct": round(eer * 100.0, 2),
        "min_tdcf": round(mtdcf, 4),
        "f1_pct": round(f1 * 100.0, 2),
        "threshold": round(thr, 4),
    }
    if groups is not None:
        groups = np.asarray(groups)
        sub = {}
        for g in sorted(set(groups.tolist())):
            m = groups == g
            if np.sum(labels[m] == 1) >= 2 and np.sum(labels[m] == 0) >= 2:
                g_eer, _ = compute_eer(scores[m & (labels == 1)], scores[m & (labels == 0)])
                sub[str(g)] = round(g_eer * 100.0, 2)
        out["group_eer_pct"] = sub
    return out
