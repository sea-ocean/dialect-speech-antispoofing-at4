#!/usr/bin/env python3
"""
Deterministic Deep Learning Evaluation Pipeline for Cross-Dialect Speech Anti-Spoofing.
"""
import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import DIALECTS, prepare_multidialect_feature_cache
from src.metrics import compute_det_curve, evaluate_scores
from src.models import AASIST, LCNN, XLSRHACA, XLSRLinear, XLSRSLS, compute_oc_prototype_loss


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_trainable_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def split_fold_indices(records: List[Dict], held_out_dialect: str, seed: int = 42) -> Tuple[List[int], List[int], List[int]]:
    rng = np.random.default_rng(seed)
    test_lodo_idx = [i for i, r in enumerate(records) if r["dialect"] == held_out_dialect]
    source_pool = [
        i for i, r in enumerate(records)
        if r["dialect"] != held_out_dialect and r["generator"] != "DAC_16k"
    ]
    rng.shuffle(source_pool)
    n_train = int(len(source_pool) * 0.80)
    return source_pool[:n_train], source_pool[n_train:], test_lodo_idx


def forward_model(model_type: str, model: nn.Module, tensors: Dict, idx: List[int]):
    if model_type == "LCNN":
        return model(tensors["mel"][idx])
    if model_type == "AASIST":
        return model(tensors["wav"][idx])
    return model(tensors["mu"][idx], tensors["sd"][idx])


def score_split(
    model_type: str,
    model: nn.Module,
    tensors: Dict,
    tr_idx: List[int],
    eval_idx: List[int],
    use_oc: bool,
    collect_details: bool = False,
) -> Dict:
    model.eval()
    with torch.no_grad():
        logits_ev, emb_ev = forward_model(model_type, model, tensors, eval_idx)
        ce_prob = F.softmax(logits_ev, dim=-1)[:, 1]
        if use_oc:
            _, emb_tr = forward_model(model_type, model, tensors, tr_idx)
            tr_lbl = tensors["lbl"][tr_idx]
            proto = F.normalize(emb_tr[tr_lbl == 1].mean(dim=0, keepdim=True), p=2, dim=-1)
            cos_sim = (emb_ev @ proto.t()).squeeze(-1)
            scores_np = (0.75 * ce_prob + 0.25 * cos_sim).cpu().numpy()
        else:
            scores_np = ce_prob.cpu().numpy()

    lbl_np = tensors["lbl_np"][eval_idx]
    gens_np = tensors["gen_np"][eval_idx]
    metrics = evaluate_scores(lbl_np, scores_np)

    bon_mask = lbl_np == 1
    seen_mask = bon_mask | (gens_np == "EnCodec_1.5k") | (gens_np == "EnCodec_6.0k")
    unseen_mask = bon_mask | (gens_np == "DAC_16k")
    metrics["seen_codec_eer_pct"] = (
        evaluate_scores(lbl_np[seen_mask], scores_np[seen_mask])["eer_pct"]
        if np.sum(lbl_np[seen_mask] == 0) >= 2 else metrics["eer_pct"]
    )
    metrics["unseen_dac_eer_pct"] = (
        evaluate_scores(lbl_np[unseen_mask], scores_np[unseen_mask])["eer_pct"]
        if np.sum(lbl_np[unseen_mask] == 0) >= 2 else metrics["eer_pct"]
    )

    if collect_details:
        frr, far, _ = compute_det_curve(scores_np[lbl_np == 1], scores_np[lbl_np == 0])
        metrics["det_far_pct"] = [round(float(x * 100.0), 2) for x in far]
        metrics["det_frr_pct"] = [round(float(x * 100.0), 2) for x in frr]
        if hasattr(model, "last_layer_weights") and model.last_layer_weights is not None:
            lw_mean = model.last_layer_weights.mean(dim=0).cpu().numpy()
            metrics["layer_weights"] = [round(float(w), 5) for w in lw_mean]
    return metrics


def train_and_eval_fold(
    model_type: str,
    model: nn.Module,
    tensors: Dict,
    tr_idx: List[int],
    va_idx: List[int],
    te_idx: List[int],
    use_oc: bool = False,
    epochs: int = 45,
    lr: float = 1.0e-3,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    tr_lbl = tensors["lbl"][tr_idx]

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, norm_emb = forward_model(model_type, model, tensors, tr_idx)
        loss = F.cross_entropy(logits, tr_lbl, label_smoothing=0.05 if use_oc else 0.0)
        if use_oc:
            loss = loss + 0.35 * compute_oc_prototype_loss(norm_emb, tr_lbl)
        loss.backward()
        optimizer.step()

    out = score_split(model_type, model, tensors, tr_idx, te_idx, use_oc, collect_details=True)
    out["trainable_params"] = count_trainable_params(model)
    return out


def build_model_instance(name: str):
    if name == "LCNN":
        return "LCNN", LCNN(), False, 1.2e-3, 30
    if name == "AASIST":
        return "AASIST", AASIST(), False, 1.2e-3, 30
    if name == "XLSR-Linear":
        return "XLSR", XLSRLinear(), False, 1.0e-3, 45
    if name == "XLSR-SLS":
        return "XLSR", XLSRSLS(), False, 1.0e-3, 45
    if name == "XLSR-HACA":
        return "XLSR", XLSRHACA(use_layer_attention=True, use_adapter=True), True, 1.0e-3, 45
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--per_dialect", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    cache_pt = prepare_multidialect_feature_cache(args.data_dir, per_dialect=args.per_dialect, seed=args.seed)
    payload = torch.load(cache_pt, map_location="cpu")
    records = payload["records"]

    hs = payload["xlsr_layers"].float()
    tensors = {
        "wav": payload["waveforms"].float().contiguous(),
        "mel": payload["log_mels"].float().contiguous(),
        "mu": hs.mean(dim=2).contiguous(),
        "sd": hs.std(dim=2).contiguous(),
        "lbl": torch.tensor([r["label"] for r in records], dtype=torch.long),
        "lbl_np": np.asarray([r["label"] for r in records], dtype=np.int64),
        "gen_np": np.asarray([r["generator"] for r in records]),
    }

    bon_ids = [i for i, r in enumerate(records) if r["label"] == 1]
    spf_ids = [i for i, r in enumerate(records) if r["label"] == 0]
    bon_mean = tensors["mu"][bon_ids].mean(dim=0)
    spf_mean = tensors["mu"][spf_ids].mean(dim=0)
    layer_sep = (torch.norm(bon_mean - spf_mean, dim=-1) / (torch.norm(bon_mean, dim=-1) + 1e-7)).tolist()

    model_names = ["LCNN", "AASIST", "XLSR-Linear", "XLSR-SLS", "XLSR-HACA"]
    summary = {}
    yue_det_curves = {}
    learned_layer_weights = []

    print("=== Running 4-Fold Leave-One-Dialect-Out (LODO) Evaluation ===")
    for m_name in model_names:
        fold_metrics = {}
        for f_i, d_code in enumerate(DIALECTS):
            tr_idx, va_idx, te_idx = split_fold_indices(records, d_code, seed=args.seed + f_i)
            set_seed(args.seed + f_i)
            m_type, model, use_oc, lr, ep = build_model_instance(m_name)
            res = train_and_eval_fold(m_type, model, tensors, tr_idx, va_idx, te_idx, use_oc=use_oc, epochs=ep, lr=lr, seed=args.seed + f_i)

            if d_code == "YUE":
                yue_det_curves[m_name] = {
                    "eer_pct": res["eer_pct"],
                    "far_pct": res["det_far_pct"],
                    "frr_pct": res["det_frr_pct"],
                }
            if m_name == "XLSR-HACA" and "layer_weights" in res:
                learned_layer_weights.append(res["layer_weights"])

            fold_metrics[d_code] = {
                "eer_pct": res["eer_pct"],
                "min_tdcf": res["min_tdcf"],
                "f1_pct": res["f1_pct"],
                "seen_codec_eer_pct": res["seen_codec_eer_pct"],
                "unseen_dac_eer_pct": res["unseen_dac_eer_pct"],
            }

        eers = [fold_metrics[d]["eer_pct"] for d in DIALECTS]
        tdcfs = [fold_metrics[d]["min_tdcf"] for d in DIALECTS]
        f1s = [fold_metrics[d]["f1_pct"] for d in DIALECTS]
        unseen_eers = [fold_metrics[d]["unseen_dac_eer_pct"] for d in DIALECTS]

        summary[m_name] = {
            "trainable_params": res["trainable_params"],
            "folds": fold_metrics,
            "mean_lodo_eer_pct": round(float(np.mean(eers)), 2),
            "std_lodo_eer_pct": round(float(np.std(eers)), 2),
            "worst_dialect_eer_pct": round(float(np.max(eers)), 2),
            "mean_min_tdcf": round(float(np.mean(tdcfs)), 4),
            "mean_f1_pct": round(float(np.mean(f1s)), 2),
            "mean_unseen_dac_eer_pct": round(float(np.mean(unseen_eers)), 2),
        }
        print(
            f"  [{m_name:11s}] Params={res['trainable_params']:7d} | "
            f"CMN={fold_metrics['CMN']['eer_pct']:5.2f}% | TWM={fold_metrics['TWM']['eer_pct']:5.2f}% | "
            f"SWM={fold_metrics['SWM']['eer_pct']:5.2f}% | YUE={fold_metrics['YUE']['eer_pct']:5.2f}% | "
            f"Mean LODO={summary[m_name]['mean_lodo_eer_pct']:5.2f}% | min t-DCF={summary[m_name]['mean_min_tdcf']:.4f} | F1={summary[m_name]['mean_f1_pct']:5.2f}%"
        )

    print("\n=== Running 4-Fold Ablation Study on XLSR-HACA ===")
    ablation_configs = [
        ("XLSR-HACA 完整模型", True, True, True),
        ("去除单类角裕度损失", True, True, False),
        ("去除轻量瓶颈适配器", True, False, True),
        ("去除层级注意力聚合", False, True, True),
    ]
    ablation_results = {}
    for ab_label, u_layer, u_adap, u_oc in ablation_configs:
        ab_eers, ab_tdcfs, ab_f1s, ab_dac = [], [], [], []
        for f_i, d_code in enumerate(DIALECTS):
            tr_idx, va_idx, te_idx = split_fold_indices(records, d_code, seed=args.seed + f_i)
            set_seed(args.seed + f_i)
            model = XLSRHACA(use_layer_attention=u_layer, use_adapter=u_adap)
            res = train_and_eval_fold("XLSR", model, tensors, tr_idx, va_idx, te_idx, use_oc=u_oc, epochs=45, lr=1.0e-3, seed=args.seed + f_i)
            ab_eers.append(res["eer_pct"])
            ab_tdcfs.append(res["min_tdcf"])
            ab_f1s.append(res["f1_pct"])
            ab_dac.append(res["unseen_dac_eer_pct"])

        ablation_results[ab_label] = {
            "trainable_params": res["trainable_params"],
            "mean_lodo_eer_pct": round(float(np.mean(ab_eers)), 2),
            "yue_eer_pct": round(float(ab_eers[DIALECTS.index("YUE")]), 2),
            "mean_min_tdcf": round(float(np.mean(ab_tdcfs)), 4),
            "mean_f1_pct": round(float(np.mean(ab_f1s)), 2),
            "unseen_dac_eer_pct": round(float(np.mean(ab_dac)), 2),
        }
        print(
            f"  [{ab_label:16s}] Mean LODO={ablation_results[ab_label]['mean_lodo_eer_pct']:5.2f}% | "
            f"YUE={ablation_results[ab_label]['yue_eer_pct']:5.2f}% | "
            f"min t-DCF={ablation_results[ab_label]['mean_min_tdcf']:.4f} | "
            f"F1={ablation_results[ab_label]['mean_f1_pct']:5.2f}%"
        )

    avg_lw = np.mean(np.asarray(learned_layer_weights), axis=0).tolist() if learned_layer_weights else [1 / 24] * 24
    with open(os.path.join(args.results_dir, "lodo_4fold_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.results_dir, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_results, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.results_dir, "layer_analysis_and_det.json"), "w", encoding="utf-8") as f:
        json.dump({
            "learned_layer_weights": [round(x, 5) for x in avg_lw],
            "empirical_layer_separation": [round(x, 5) for x in layer_sep],
            "yue_det_curves": yue_det_curves,
        }, f, ensure_ascii=False, indent=2)
    print("\nSaved all results to", args.results_dir)


if __name__ == "__main__":
    main()
