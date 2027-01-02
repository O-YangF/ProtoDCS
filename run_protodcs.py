"""Official PyTorch implementation of ProtoDCS (IEEE TCSVT 2026).

Paper:
    ProtoDCS: Toward Robust and Efficient Open-Set Test-Time Adaptation
    for Vision-Language Models
    Wei Luo*, Yangfan Ou*, Jin Deng, Zeshuai Deng, Xiquan Yan,
    Zhiquan Wen, and Mingkui Tan
    IEEE Transactions on Circuits and Systems for Video Technology,
    Vol. 36, No. 11, pp. 16963-16977, November 2026.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import math
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn import metrics
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import yaml


# =============================================================================
# CLI Arguments
# =============================================================================

def get_arguments() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="ProtoDCS: Open-Set Test-Time Adaptation for VLMs")
    parser.add_argument(
        "--config",
        dest="config",
        required=True,
        help="Path to a YAML config file or a directory of dataset-specific YAML configs.",
    )
    parser.add_argument(
        "--datasets",
        dest="datasets",
        type=str,
        required=True,
        help="Slash-separated dataset identifiers (e.g., I/A/V/R/S or ood1/ood2/...).",
    )
    parser.add_argument(
        "--data-root",
        dest="data_root",
        type=str,
        default="./dataset/",
        help="Root directory containing datasets.",
    )
    parser.add_argument(
        "--backbone",
        dest="backbone",
        type=str,
        choices=["RN50", "ViT-B/16"],
        required=True,
        help="Frozen CLIP visual backbone.",
    )
    parser.add_argument(
        "--coop",
        dest="coop",
        action="store_true",
        help="Use CoOp weights for text prototype initialization.",
    )
    parser.add_argument(
        "--seeds",
        dest="seeds",
        type=int,
        nargs="+",
        default=[1],
        help="Random seed(s) for test-stream ordering (e.g., --seeds 42 100 2026).",
    )
    return parser.parse_args()


# =============================================================================
# Core Algorithmic Components (Equations 2-13, Algorithms 1-2)
# =============================================================================

def calculate_edua_uncertainty(
    logits: torch.Tensor,
    lambda_au: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Computes Evidential Aleatoric (AU) and Epistemic (EU) Uncertainty (Eq. 6-7).

    Given raw evidence logits z, sets e = ReLU(z), alpha = e + 1, S = sum(alpha):
        AU = -sum_k (alpha_k / S) * (psi(alpha_k + 1) - psi(S + 1))
        EU = K / S
        L_EDUA = lambda_au * AU + EU
    """
    if not isinstance(logits, torch.Tensor) or logits.numel() == 0 or logits.size(-1) == 0:
        device = logits.device if isinstance(logits, torch.Tensor) else torch.device("cpu")
        return {
            "total_uncertainty": torch.tensor(0.0, device=device),
            "aleatoric_uncertainty": torch.tensor(0.0, device=device),
            "epistemic_uncertainty": torch.tensor(1.0, device=device),
        }

    k_classes = logits.size(-1)
    evidence = F.relu(logits)
    alpha = evidence + 1.0
    strength = torch.clamp(alpha.sum(dim=-1, keepdim=True), min=1e-9)

    au = -torch.sum(
        (alpha / strength) * (torch.digamma(alpha + 1.0) - torch.digamma(strength + 1.0)),
        dim=-1,
    )
    eu = (float(k_classes) / strength).squeeze(-1)
    total_unc = float(lambda_au) * au + eu

    return {
        "total_uncertainty": total_unc.mean(),
        "aleatoric_uncertainty": au.mean(),
        "epistemic_uncertainty": eu.mean(),
    }


def infonce_loss(
    query: torch.Tensor,
    positive_key: torch.Tensor,
    temperature: float = 0.01,
) -> torch.Tensor:
    """Computes cross-modal InfoNCE alignment loss between matched visual and text prototypes."""
    q = F.normalize(query, dim=-1)
    k = F.normalize(positive_key, dim=-1)
    logits = (q @ k.transpose(-2, -1)) / temperature
    labels = torch.arange(q.shape[0], dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, labels, reduction="mean")


def update_cache(
    cache: Dict[int, List[List[torch.Tensor]]],
    pred: int,
    features_logits: List[torch.Tensor],
    shot_capacity: int,
    similarity_threshold: float = 0.9,
    lambda_au: float = 1.0,
) -> Dict[int, List[List[torch.Tensor]]]:
    """Diversity-aware visual cache update (Algorithm 2).

    Checks the globally most similar cached feature first:
      - If cosine similarity exceeds `similarity_threshold`, replaces that item iff the new
        sample has strictly lower aleatoric uncertainty (AU).
      - Otherwise, appends if under `shot_capacity`, or replaces the highest-AU cached item.
    """
    with torch.no_grad():
        new_feature = features_logits[0].squeeze()
        new_logits = features_logits[1]
        item_to_cache = [new_feature, new_logits]
        new_au = float(
            calculate_edua_uncertainty(new_logits, lambda_au=lambda_au)["aleatoric_uncertainty"].item()
        )

        if pred not in cache:
            cache[pred] = []

        if len(cache[pred]) == 0:
            cache[pred].append(item_to_cache)
            return cache

        cached_features = torch.stack([item[0].squeeze() for item in cache[pred]], dim=0)
        cached_aus = torch.stack(
            [
                calculate_edua_uncertainty(item[1], lambda_au=lambda_au)["aleatoric_uncertainty"]
                for item in cache[pred]
            ]
        )
        similarities = F.cosine_similarity(new_feature.unsqueeze(0), cached_features, dim=1)
        best_sim_val, best_sim_idx_t = similarities.max(dim=0)
        best_sim_idx = int(best_sim_idx_t.item())

        if float(best_sim_val.item()) > similarity_threshold:
            if new_au < float(cached_aus[best_sim_idx].item()):
                cache[pred][best_sim_idx] = item_to_cache
            return cache

        if len(cache[pred]) < shot_capacity:
            cache[pred].append(item_to_cache)
            return cache

        worst_idx = int(cached_aus.argmax().item())
        cache[pred][worst_idx] = item_to_cache
        return cache


def cache_key_value(
    image_features: torch.Tensor,
    cache: Dict[int, List[List[torch.Tensor]]],
    clip_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Constructs class-mean visual prototype keys [D, M] and one-hot class values [M, K]."""
    with torch.no_grad():
        device = image_features.device
        dtype = image_features.dtype
        num_classes = clip_weights.size(1)

        if not cache:
            return (
                torch.empty((image_features.shape[1], 0), device=device, dtype=dtype),
                torch.empty((0, num_classes), device=device, dtype=dtype),
                [],
            )

        valid_classes = [idx for idx in sorted(cache.keys()) if cache[idx]]
        if not valid_classes:
            return (
                torch.empty((image_features.shape[1], 0), device=device, dtype=dtype),
                torch.empty((0, num_classes), device=device, dtype=dtype),
                [],
            )

        class_keys = []
        for class_idx in valid_classes:
            valid_features = [item[0].squeeze() for item in cache[class_idx] if isinstance(item[0], torch.Tensor)]
            if valid_features:
                class_keys.append(torch.mean(torch.stack(valid_features, dim=0), dim=0))

        if not class_keys:
            return (
                torch.empty((image_features.shape[1], 0), device=device, dtype=dtype),
                torch.empty((0, num_classes), device=device, dtype=dtype),
                [],
            )

        cache_keys = torch.stack(class_keys, dim=0).permute(1, 0)  # [D, M]
        cache_values = F.one_hot(
            torch.tensor(valid_classes, dtype=torch.long, device=device),
            num_classes=num_classes,
        ).to(dtype=dtype)
        return cache_keys, cache_values, valid_classes


def compute_cache_affinity(
    image_features: torch.Tensor,
    cache_keys: Optional[torch.Tensor],
    cache_values: Optional[torch.Tensor],
    alpha: float,
    beta: float,
    num_classes: int,
) -> torch.Tensor:
    """Computes visual prototype affinity response: alpha * exp(-beta * (1 - f_v @ P_v)) @ V."""
    if cache_keys is None or cache_keys.numel() == 0 or cache_keys.shape[1] == 0:
        return torch.zeros(
            (image_features.shape[0], num_classes),
            device=image_features.device,
            dtype=image_features.dtype,
        )
    affinity = image_features @ cache_keys  # [B, M]
    if cache_values is None or affinity.shape[1] != cache_values.shape[0]:
        return torch.zeros(
            (image_features.shape[0], num_classes),
            device=image_features.device,
            dtype=image_features.dtype,
        )
    return alpha * torch.exp((-1.0) * (beta - beta * affinity)) @ cache_values


class TextResidue(nn.Module):
    """Zero-initialized learnable text prototype residual Delta P_t (Eq. 4)."""

    def __init__(self, clip_weights: torch.Tensor):
        super().__init__()
        self.feat_dim, self.cate_num = clip_weights.shape
        self.residual = nn.Parameter(
            torch.zeros(
                [self.feat_dim, self.cate_num],
                dtype=clip_weights.dtype,
                device=clip_weights.device,
            ),
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.clone() + self.residual, dim=0)


class PositiveCacheResidue(nn.Module):
    """Zero-initialized learnable visual prototype residual Delta P_v (Eq. 4)."""

    def __init__(self, pos_cache_keys: torch.Tensor):
        super().__init__()
        if isinstance(pos_cache_keys, torch.Tensor) and pos_cache_keys.ndim == 2 and pos_cache_keys.shape[1] > 0:
            self.feat_dim, self.cache_size = pos_cache_keys.shape
            self.residual = nn.Parameter(
                torch.zeros(
                    [self.feat_dim, self.cache_size],
                    dtype=pos_cache_keys.dtype,
                    device=pos_cache_keys.device,
                ),
                requires_grad=True,
            )
        else:
            self.feat_dim, self.cache_size = 0, 0
            self.register_buffer("residual", torch.zeros([0, 0]), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cache_size == 0 or not isinstance(self.residual, nn.Parameter) or x.shape[1] != self.cache_size:
            return x
        return F.normalize(x.clone() + self.residual, dim=0)


# =============================================================================
# Evaluation Metrics (ECE and Exact O(N log N) OSCR-AU)
# =============================================================================

def calculate_ece(
    preds: Sequence[int],
    confs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 15,
) -> float:
    """Calculates Expected Calibration Error (ECE) on in-distribution predictions."""
    preds_arr = np.asarray(preds, dtype=np.int64)
    confs_arr = np.asarray(confs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if preds_arr.size == 0:
        return 0.0

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confs_arr > bin_lower) & (confs_arr <= bin_upper)
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(preds_arr[in_bin] == labels_arr[in_bin]))
            avg_conf_in_bin = float(np.mean(confs_arr[in_bin]))
            ece += abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece)


def get_oscr_au(
    score_ind: Sequence[float],
    score_ood: Sequence[float],
    pred: Sequence[int],
    y_ind: Sequence[int],
) -> float:
    """Calculates exact Area Under the Open-Set Classification Rate curve (OSCR-AU).

    Assumes higher openness score indicates more OOD-like samples (predicted ID iff score < t).
    """
    s_id = np.asarray(score_ind, dtype=np.float64)
    s_ood = np.asarray(score_ood, dtype=np.float64)
    p_id = np.asarray(pred, dtype=np.int64)
    y_id = np.asarray(y_ind, dtype=np.int64)
    if s_id.size == 0 or s_ood.size == 0:
        return 0.0

    thresholds = np.unique(np.concatenate([s_id, s_ood]))
    thresholds = np.append(thresholds, float(thresholds[-1]) + 1.0)
    correct_scores = np.sort(s_id[p_id == y_id])
    ood_sorted = np.sort(s_ood)
    ccr = np.searchsorted(correct_scores, thresholds, side="left") / float(s_id.size)
    fpr = np.searchsorted(ood_sorted, thresholds, side="left") / float(s_ood.size)
    return float(metrics.auc(fpr, ccr))


# =============================================================================
# Online ProtoDCS Adaptation Engine (Algorithm 1)
# =============================================================================

class ProtoDCSAdapter:
    """Stateful online ProtoDCS test-time adapter executing Algorithm 1 per test sample."""

    def __init__(self, cfg: Dict[str, Any], clip_weights_init: torch.Tensor):
        self.cfg = cfg
        pos_cfg = cfg.get("positive", {})
        strategy_cfg = cfg.get("strategy_params", {})
        lr_cfg = cfg.get("learning_rate", {})

        self.scenario = str(cfg.get("scenario_type", "open-set"))
        self.is_open_set = self.scenario == "open-set"

        # Visual cache parameters
        self.pos_enabled = bool(pos_cfg.get("enabled", True))
        self.shot_capacity = int(pos_cfg.get("shot_capacity", 5))
        self.alpha = float(pos_cfg.get("alpha", 0.5))
        self.beta = float(pos_cfg.get("beta", 9.5))
        self.similarity_threshold = float(strategy_cfg.get("similarity_threshold", 0.9))

        # Stage 1: First-Check dynamic percentile thresholds
        self.window_size_ab = int(strategy_cfg.get("window_size_ab", 100))
        self.min_samples_ab = int(strategy_cfg.get("min_samples_ab", 100))
        self.update_ab_every_n_steps = int(strategy_cfg.get("update_ab_every_n_steps", 1))
        self.percentile_a = float(strategy_cfg.get("percentile_a", 30.0))
        self.percentile_b = float(strategy_cfg.get("percentile_b", 60.0))
        self.fallback_thresh_a = float(strategy_cfg.get("fallback_thresh_a", 0.3))
        self.fallback_thresh_b = float(strategy_cfg.get("fallback_thresh_b", 0.6))

        # Stage 2: EDUA optimization hyperparameters
        self.lr_text = float(lr_cfg.get("text", 2.5e-4))
        self.lr_image = float(lr_cfg.get("image", 7.5e-3))
        self.lambda_au = float(lr_cfg.get("lambda_au", 1.0))
        self.lambda_align = float(lr_cfg.get("lambda_align", 0.2))
        self.infonce_temp = float(lr_cfg.get("infonce_temp", 0.01))
        self.adam_eps = float(lr_cfg.get("adam_eps", 1e-3))
        self.weight_decay = float(lr_cfg.get("weight_decay", 0.1))

        # Stage 3: Final-Verification sliding-window 2-component GMM
        self.window_size_c = int(strategy_cfg.get("window_size_c", 100))
        self.min_samples_gmm = int(strategy_cfg.get("min_samples_for_gmm", 100))
        self.gmm_refit_interval = int(strategy_cfg.get("gmm_refit_interval", 100))
        self.gmm_ood_prob_threshold = float(strategy_cfg.get("gmm_ood_probability_threshold", 0.5))
        self.fallback_os_threshold = float(strategy_cfg.get("fallback_os_threshold", 0.7))
        self.gmm_tol = float(strategy_cfg.get("gmm_convergence_tol", 1e-5))
        self.gmm_n_init = int(strategy_cfg.get("gmm_n_init", 3))

        # Stage 4: Adaptive quality gate & conservative text CMA
        self.quality_gate_warmup = int(strategy_cfg.get("quality_gate_warmup", 100))
        self.quality_gate_percentile = float(strategy_cfg.get("quality_gate_percentile", 30.0))
        self.quality_gate_ema_gamma = float(strategy_cfg.get("quality_gate_ema_gamma", 0.01))
        self.cma_prior_count = int(strategy_cfg.get("cma_prior_count", 1))

        # Online state
        self.clip_weights_global = clip_weights_init.detach().clone().float()
        self.k_known = self.clip_weights_global.size(1)
        self.pos_cache: Dict[int, List[List[torch.Tensor]]] = {}
        self.num_avg = self.cma_prior_count
        self.step_idx = 0

        self.initial_os_window: deque = deque(maxlen=self.window_size_ab)
        self.current_thresh_a = self.fallback_thresh_a
        self.current_thresh_b = self.fallback_thresh_b

        self.final_os_window: deque = deque(maxlen=self.window_size_c)
        self.current_thresh_c = self.fallback_os_threshold
        self.last_valid_thresh_c = self.fallback_os_threshold
        self.gmm_model: Optional[GaussianMixture] = None
        self.samples_since_gmm_refit = 0
        self.gmm_fit_counter = 0

        self.q_gate_warmup_aus: List[float] = []
        self.q_gate_theta_q: Optional[float] = None

        # Runtime counters
        self.text_id_updates = 0
        self.cache_s1_updates = 0
        self.opt_steps = 0

    def step(self, image_features: torch.Tensor) -> Dict[str, Any]:
        """Processes a single test sample feature vector `[1, D]` and updates online state."""
        feat = image_features.detach().float()
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)

        i = self.step_idx
        self.step_idx += 1

        # --- Stage 1: First-Check ---
        clip_weights_local = self.clip_weights_global.clone().detach()
        raw_cos_init = feat @ clip_weights_local  # [1, K]
        initial_logits = 100.0 * raw_cos_init
        initial_pred = int(initial_logits.topk(1, 1, True, True)[1].item())

        initial_cos_sim = F.cosine_similarity(feat, clip_weights_local.t(), dim=1)
        os_score_initial = float((1.0 - initial_cos_sim.max(dim=0).values).item())

        if self.is_open_set:
            if np.isfinite(os_score_initial):
                self.initial_os_window.append(os_score_initial)
            if (i + 1) % self.update_ab_every_n_steps == 0 and len(self.initial_os_window) >= self.min_samples_ab:
                w_np = np.array(self.initial_os_window, dtype=np.float64)
                w_fin = w_np[np.isfinite(w_np)]
                if w_fin.size >= self.min_samples_ab:
                    self.current_thresh_a = float(np.percentile(w_fin, self.percentile_a))
                    self.current_thresh_b = float(np.percentile(w_fin, self.percentile_b))
                else:
                    self.current_thresh_a = self.fallback_thresh_a
                    self.current_thresh_b = self.fallback_thresh_b

        # Diversity-aware visual cache admission
        if self.pos_enabled:
            admit_cache = (not self.is_open_set) or (os_score_initial < self.current_thresh_a)
            if admit_cache:
                update_cache(
                    self.pos_cache,
                    initial_pred,
                    [feat, raw_cos_init],
                    shot_capacity=self.shot_capacity,
                    similarity_threshold=self.similarity_threshold,
                    lambda_au=self.lambda_au,
                )
                self.cache_s1_updates += 1

            pos_cache_keys, pos_cache_values, cached_classes = cache_key_value(
                feat, self.pos_cache, clip_weights_local
            )
            pos_cache_residue = (
                PositiveCacheResidue(pos_cache_keys)
                if (pos_cache_keys.numel() > 0 and pos_cache_keys.shape[1] > 0)
                else None
            )
        else:
            pos_cache_keys, pos_cache_values, cached_classes, pos_cache_residue = None, None, [], None

        # --- Stage 2: EDUA Temporary Prototype Simulation ---
        text_residue = TextResidue(clip_weights_local)
        is_first_check_ood = self.is_open_set and (os_score_initial >= self.current_thresh_b)

        if not is_first_check_ood:
            text_residue.train()
            has_active_v_res = (
                self.pos_enabled
                and pos_cache_keys is not None
                and pos_cache_values is not None
                and pos_cache_residue is not None
                and pos_cache_residue.cache_size > 0
                and pos_cache_residue.cache_size == pos_cache_keys.shape[1]
                and isinstance(pos_cache_residue.residual, nn.Parameter)
            )
            if has_active_v_res:
                pos_cache_residue.train()

            new_clip_weights = text_residue(clip_weights_local)
            raw_cos_opt = feat @ new_clip_weights

            cache_affinity_opt = None
            new_pos_cache_keys = None
            if has_active_v_res:
                new_pos_cache_keys = pos_cache_residue(pos_cache_keys)
                cache_affinity_opt = compute_cache_affinity(
                    feat, new_pos_cache_keys, pos_cache_values, self.alpha, self.beta, self.k_known
                )

            ev_logits = raw_cos_opt + cache_affinity_opt if cache_affinity_opt is not None else raw_cos_opt
            edua_metrics = calculate_edua_uncertainty(ev_logits, lambda_au=self.lambda_au)
            loss_components = [edua_metrics["total_uncertainty"]]

            if has_active_v_res and cached_classes and new_pos_cache_keys is not None:
                text_weights_align = new_clip_weights[:, cached_classes]
                if new_pos_cache_keys.shape[1] == text_weights_align.shape[1] and new_pos_cache_keys.shape[1] > 0:
                    align_loss = infonce_loss(
                        new_pos_cache_keys.t(), text_weights_align.t(), temperature=self.infonce_temp
                    )
                    loss_components.append(align_loss * self.lambda_align)

            loss = sum(loss_components)
            if loss.requires_grad and float(loss.item()) > 0.0:
                opt_params = [
                    {
                        "params": text_residue.parameters(),
                        "lr": self.lr_text,
                        "eps": self.adam_eps,
                        "weight_decay": self.weight_decay,
                    }
                ]
                if has_active_v_res and pos_cache_residue is not None:
                    opt_params.append(
                        {
                            "params": pos_cache_residue.parameters(),
                            "lr": self.lr_image,
                            "eps": self.adam_eps,
                            "weight_decay": self.weight_decay,
                        }
                    )
                optimizer = torch.optim.AdamW(opt_params)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.opt_steps += 1

        # --- Stage 3 & Stage 4: Refined Prediction, Final-Verification GMM, and Evolution ---
        text_residue.eval()
        if pos_cache_residue is not None:
            pos_cache_residue.eval()

        with torch.no_grad():
            eval_clip_weights = text_residue(clip_weights_local)
            eval_raw_cos = feat @ eval_clip_weights
            eval_clip_logits = 100.0 * eval_raw_cos
            eval_cache_affinity = None

            if (
                self.pos_enabled
                and pos_cache_keys is not None
                and pos_cache_values is not None
                and pos_cache_residue is not None
                and pos_cache_residue.cache_size > 0
                and pos_cache_residue.cache_size == pos_cache_keys.shape[1]
                and isinstance(pos_cache_residue.residual, nn.Parameter)
            ):
                eval_pos_cache_keys = pos_cache_residue(pos_cache_keys)
                eval_cache_affinity = compute_cache_affinity(
                    feat, eval_pos_cache_keys, pos_cache_values, self.alpha, self.beta, self.k_known
                )

            # Dual-source probability-space fusion (Eq. 11-12)
            probs_text = F.softmax(eval_clip_logits, dim=-1)
            pred_scores = probs_text + eval_cache_affinity if eval_cache_affinity is not None else probs_text
            pred_class = int(pred_scores.topk(1, 1, True, True)[1].item())
            fused_norm = pred_scores / torch.clamp(pred_scores.sum(dim=-1, keepdim=True), min=1e-12)
            conf_for_ece = float(torch.max(fused_norm, dim=-1).values.item())

            # Refined openness score (Eq. 2)
            final_cos_sim = F.cosine_similarity(feat, eval_clip_weights.t(), dim=1)
            os_score_final = float((1.0 - final_cos_sim.max(dim=0).values).item())

            ev_final = eval_raw_cos + eval_cache_affinity if eval_cache_affinity is not None else eval_raw_cos
            final_edua = calculate_edua_uncertainty(ev_final, lambda_au=self.lambda_au)
            final_au = float(final_edua["aleatoric_uncertainty"].item())
            final_eu = float(final_edua["epistemic_uncertainty"].item())

        # Sliding-window 2-component GMM verification
        predicted_as_ood = False
        if self.is_open_set:
            if np.isfinite(os_score_final):
                self.final_os_window.append(os_score_final)
            self.samples_since_gmm_refit += 1

            if len(self.final_os_window) >= self.min_samples_gmm and self.samples_since_gmm_refit >= self.gmm_refit_interval:
                self.samples_since_gmm_refit = 0
                fit_ok = False
                try:
                    w_c = np.array(self.final_os_window, dtype=np.float64).reshape(-1, 1)
                    w_fin = w_c[np.isfinite(w_c).flatten()]
                    if w_fin.size >= max(2, self.min_samples_gmm):
                        temp_gmm = GaussianMixture(
                            n_components=2,
                            random_state=0,
                            n_init=self.gmm_n_init,
                            tol=self.gmm_tol,
                            reg_covar=1e-6,
                        )
                        temp_gmm.fit(w_fin)
                        if temp_gmm.converged_:
                            self.gmm_model = temp_gmm
                            means_c = self.gmm_model.means_.flatten()
                            if len(means_c) == 2:
                                self.current_thresh_c = float((means_c[0] + means_c[1]) / 2.0)
                                self.last_valid_thresh_c = self.current_thresh_c
                                fit_ok = True
                                self.gmm_fit_counter += 1
                except Exception:
                    pass
                if not fit_ok:
                    self.current_thresh_c = self.last_valid_thresh_c
            else:
                self.current_thresh_c = self.last_valid_thresh_c

        if np.isfinite(os_score_final):
            if self.gmm_model is not None and getattr(self.gmm_model, "converged_", False):
                probs_c = self.gmm_model.predict_proba(np.array([[os_score_final]], dtype=np.float64))[0]
                ood_comp_idx = int(np.argmax(self.gmm_model.means_.flatten()))
                predicted_as_ood = float(probs_c[ood_comp_idx]) > self.gmm_ood_prob_threshold
            else:
                predicted_as_ood = os_score_final >= self.current_thresh_c
        else:
            predicted_as_ood = True

        # Stage 4: Asymmetric global text prototype evolution (strictly zero OOD updates)
        if not predicted_as_ood:
            allow_cma = False
            if self.q_gate_theta_q is None:
                self.q_gate_warmup_aus.append(final_au)
                if len(self.q_gate_warmup_aus) >= self.quality_gate_warmup:
                    self.q_gate_theta_q = float(
                        np.percentile(
                            np.asarray(self.q_gate_warmup_aus, dtype=np.float64),
                            self.quality_gate_percentile,
                        )
                    )
            else:
                allow_cma = final_au < self.q_gate_theta_q
                self.q_gate_theta_q = (
                    (1.0 - self.quality_gate_ema_gamma) * self.q_gate_theta_q
                    + self.quality_gate_ema_gamma * final_au
                )

            if allow_cma:
                self.num_avg += 1
                self.clip_weights_global = (
                    self.clip_weights_global * (self.num_avg / (self.num_avg + 1.0))
                    + eval_clip_weights * (1.0 / (self.num_avg + 1.0))
                )
                self.clip_weights_global = F.normalize(self.clip_weights_global, p=2, dim=0)
                self.text_id_updates += 1

        return {
            "pred_class": pred_class,
            "conf_for_ece": conf_for_ece,
            "os_score_final": os_score_final,
            "predicted_as_ood": predicted_as_ood,
            "final_au": final_au,
            "final_eu": final_eu,
        }


def run_protodcs_on_features(
    cfg: Dict[str, Any],
    features: torch.Tensor,
    labels: Sequence[int],
    is_known_flags: Sequence[bool],
    clip_weights_init: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Runs ProtoDCS on precomputed L2-normalized CLIP features (CPU or CUDA)."""
    if device is None:
        device = clip_weights_init.device
    feats = features.to(device=device, dtype=torch.float32)
    clip_weights = clip_weights_init.to(device=device, dtype=torch.float32)
    if clip_weights.shape[0] != feats.shape[1] and clip_weights.shape[1] == feats.shape[1]:
        clip_weights = clip_weights.t().contiguous()

    adapter = ProtoDCSAdapter(cfg, clip_weights)

    correct_total = 0
    total_samples = 0
    total_id = 0
    total_ood = 0
    csid_correct = 0
    ood_fp = 0
    ood_fn = 0

    collected_is_known: List[int] = []
    collected_os_scores: List[float] = []
    collected_os_ind: List[float] = []
    collected_os_ood: List[float] = []
    collected_preds_ind: List[int] = []
    collected_labels_ind: List[int] = []
    collected_confs_ece: List[float] = []

    for i in range(feats.shape[0]):
        true_label = int(labels[i])
        is_known = bool(is_known_flags[i])
        total_samples += 1
        if is_known:
            total_id += 1
        else:
            total_ood += 1
        collected_is_known.append(1 if is_known else 0)

        out = adapter.step(feats[i : i + 1])
        pred_cls = out["pred_class"]
        os_score = out["os_score_final"]
        pred_ood = out["predicted_as_ood"]

        if is_known:
            if true_label == pred_cls:
                csid_correct += 1
            collected_os_ind.append(os_score)
            collected_preds_ind.append(pred_cls)
            collected_labels_ind.append(true_label)
            collected_confs_ece.append(out["conf_for_ece"])
        else:
            collected_os_ood.append(os_score)

        if not pred_ood:
            if is_known and true_label == pred_cls:
                correct_total += 1
        else:
            if not is_known:
                correct_total += 1

        if adapter.is_open_set:
            collected_os_scores.append(os_score)
            if pred_ood and is_known:
                ood_fp += 1
            if (not pred_ood) and (not is_known):
                ood_fn += 1

    overall_acc = 100.0 * correct_total / max(1, total_samples)
    csid_acc = 100.0 * csid_correct / max(1, total_id)
    ece = calculate_ece(collected_preds_ind, collected_confs_ece, collected_labels_ind)

    auroc_pct: Optional[float] = None
    fpr95_pct: Optional[float] = None
    oscr_pct: Optional[float] = None
    if total_id > 0 and total_ood > 0 and len(collected_os_scores) == len(collected_is_known):
        y_true = np.asarray(collected_is_known, dtype=np.int64)
        scores = np.asarray(collected_os_scores, dtype=np.float64)
        auroc_pct = 100.0 * float(roc_auc_score(y_true, -scores))
        fpr_roc, tpr_roc, _ = roc_curve(y_true, -scores, pos_label=1)
        fpr95_pct = 100.0 * float(fpr_roc[np.where(tpr_roc >= 0.95)[0][0]]) if np.any(tpr_roc >= 0.95) else 100.0
        oscr_pct = 100.0 * get_oscr_au(collected_os_ind, collected_os_ood, collected_preds_ind, collected_labels_ind)

    return {
        "csid_acc": csid_acc,
        "overall_acc": overall_acc,
        "auroc": auroc_pct,
        "fpr95": fpr95_pct,
        "oscr": oscr_pct,
        "ece": ece,
        "id_false_rejection_rate": 100.0 * ood_fp / max(1, total_id),
        "ood_false_accept_rate": 100.0 * ood_fn / max(1, total_ood) if total_ood > 0 else 0.0,
        "gmm_fits": adapter.gmm_fit_counter,
        "text_id_updates": adapter.text_id_updates,
        "cache_s1_updates": adapter.cache_s1_updates,
        "opt_steps": adapter.opt_steps,
        "os_scores_final": collected_os_scores,
    }


def run_protodcs(
    cfg: Dict[str, Any],
    loader: Any,
    clip_model: Any,
    clip_weights: torch.Tensor,
    dataset_name: str,
    known_indices: Sequence[int],
) -> Tuple[float, float, float, float, float, float, float, Dict[str, Any], float]:
    """Runs live online ProtoDCS test-time adaptation over a PyTorch DataLoader."""
    from utils import get_clip_logits

    known_set = set(known_indices)
    adapter = ProtoDCSAdapter(cfg, clip_weights)
    clip_dtype = clip_weights.dtype

    correct_total = 0
    total_samples = 0
    total_id = 0
    total_ood = 0
    csid_correct = 0
    ood_fp = 0
    ood_fn = 0

    collected_is_known: List[int] = []
    collected_os_scores: List[float] = []
    collected_os_ind: List[float] = []
    collected_os_ood: List[float] = []
    collected_preds_ind: List[int] = []
    collected_labels_ind: List[int] = []
    collected_confs_ece: List[float] = []

    for images, target in tqdm(loader, desc=f"Testing {dataset_name}"):
        total_samples += 1
        true_label = int(target.item())
        is_known = true_label in known_set
        if is_known:
            total_id += 1
        else:
            total_ood += 1
        collected_is_known.append(1 if is_known else 0)

        with torch.no_grad():
            clip_weights_for_encode = adapter.clip_weights_global.to(dtype=clip_dtype)
            image_features, _, _, _ = get_clip_logits(images, clip_model, clip_weights_for_encode)

        out = adapter.step(image_features)
        pred_cls = out["pred_class"]
        os_score = out["os_score_final"]
        pred_ood = out["predicted_as_ood"]

        if is_known:
            if true_label == pred_cls:
                csid_correct += 1
            collected_os_ind.append(os_score)
            collected_preds_ind.append(pred_cls)
            collected_labels_ind.append(true_label)
            collected_confs_ece.append(out["conf_for_ece"])
        else:
            collected_os_ood.append(os_score)

        if not pred_ood:
            if is_known and true_label == pred_cls:
                correct_total += 1
        else:
            if not is_known:
                correct_total += 1

        if adapter.is_open_set:
            collected_os_scores.append(os_score)
            if pred_ood and is_known:
                ood_fp += 1
            if (not pred_ood) and (not is_known):
                ood_fn += 1

    final_overall_acc = 100.0 * correct_total / max(1, total_samples)
    final_csid_acc = 100.0 * csid_correct / max(1, total_id)
    final_ece = calculate_ece(collected_preds_ind, collected_confs_ece, collected_labels_ind)

    fpr_metric = ood_fp / total_id if total_id > 0 else 0.0
    fnr_metric = ood_fn / total_ood if total_ood > 0 else 0.0
    auroc_val = 1.0
    fpr_at_95_tpr_val = 0.0
    oscr_val_au = 0.0

    if adapter.is_open_set and total_id > 0 and total_ood > 0:
        oscr_val_au = get_oscr_au(
            score_ind=collected_os_ind,
            score_ood=collected_os_ood,
            pred=collected_preds_ind,
            y_ind=collected_labels_ind,
        )
        y_true = np.asarray(collected_is_known, dtype=np.int64)
        y_scores = np.asarray(collected_os_scores, dtype=np.float64)
        if len(np.unique(y_true)) > 1 and len(y_scores) == len(y_true):
            auroc_val = float(roc_auc_score(y_true, -y_scores))
            fpr_roc, tpr_roc, _ = roc_curve(y_true, -y_scores, pos_label=1)
            if np.any(tpr_roc >= 0.95):
                fpr_at_95_tpr_val = float(fpr_roc[np.where(tpr_roc >= 0.95)[0][0]])
            else:
                fpr_at_95_tpr_val = 1.0
    else:
        acc_id = final_csid_acc / 100.0
        oscr_val_au = math.sqrt(acc_id) if acc_id >= 0.0 else 0.0

    print(f"\n---- Final Results for {dataset_name} ----")
    print(f"csID Accuracy: {final_csid_acc:.2f}%")
    print(f"Overall Accuracy: {final_overall_acc:.2f}%")
    print(f"ECE (csID): {final_ece:.4f}")
    if adapter.is_open_set and total_ood > 0:
        print(f"ID vs OOD - FPR (ID as OOD): {fpr_metric:.4f}, FNR (OOD as ID): {fnr_metric:.4f}")
        print(f"AUROC: {auroc_val * 100.0:.2f}% | FPR@95TPR: {fpr_at_95_tpr_val * 100.0:.2f}% | OSCR: {oscr_val_au * 100.0:.2f}%")
    elif adapter.is_open_set:
        print(f"Closed-Set False Rejection Rate (ID as OOD): {fpr_metric * 100.0:.2f}%")
    print(
        f"GMM fits: {adapter.gmm_fit_counter} | Text CMA updates: {adapter.text_id_updates} | "
        f"Cache updates: {adapter.cache_s1_updates} | Opt steps: {adapter.opt_steps}"
    )

    raw_counts = {
        "correct_total": correct_total,
        "processed_total": total_samples,
        "id_total": total_id,
        "ood_total": total_ood,
        "fp_ood": ood_fp,
        "fn_ood": ood_fn,
        "csid_correct_count": csid_correct,
        "is_known_list": collected_is_known,
        "os_scores_final_list": collected_os_scores,
    }
    return (
        final_overall_acc,
        fpr_metric,
        fnr_metric,
        auroc_val,
        fpr_at_95_tpr_val,
        oscr_val_au,
        final_csid_acc,
        raw_counts,
        final_ece,
    )


# =============================================================================
# Main Entrypoint
# =============================================================================

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = get_arguments()

    import clip
    from utils import build_test_data_loader, clip_classifier, get_config_file

    config_path_input = args.config

    print(f"Loading CLIP backbone: {args.backbone}")
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()
    print("CLIP model loaded successfully.")

    target_datasets = args.datasets.split("/")
    dataset_group_tag = (
        f"{target_datasets[0]}_to_{target_datasets[-1]}" if len(target_datasets) > 3 else "_".join(target_datasets)
    )

    base_cfg: Dict[str, Any] = {}
    if os.path.isfile(config_path_input):
        with open(config_path_input, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}
    elif not os.path.isdir(config_path_input):
        raise FileNotFoundError(f"Configuration path not found: {config_path_input}")

    seed_summaries = []
    for seed in args.seeds:
        print(f"\n================ Seed {seed} ================")
        results_for_seed = []
        for dataset_name in target_datasets:
            _set_seed(seed)
            if os.path.isdir(config_path_input):
                current_cfg = get_config_file(config_path_input, dataset_name)
            else:
                current_cfg = deepcopy(base_cfg)

            test_loader, dataset_obj = build_test_data_loader(dataset_name, args.data_root, preprocess)
            template = getattr(dataset_obj, "template", ["a photo of a {}."])
            cupl_path = getattr(dataset_obj, "cupl_path", None)

            if hasattr(dataset_obj, "known_classnames_host"):
                known_classnames = dataset_obj.known_classnames_host
            elif hasattr(dataset_obj, "known_classnames"):
                known_classnames = dataset_obj.known_classnames
            else:
                known_classnames = [
                    "airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck",
                ]

            if hasattr(dataset_obj, "known_class_indices_host"):
                known_indices = set(dataset_obj.known_class_indices_host)
            elif hasattr(dataset_obj, "known_class_indices"):
                known_indices = set(dataset_obj.known_class_indices)
            else:
                known_indices = set(range(len(known_classnames)))

            clip_weights = clip_classifier(known_classnames, template, cupl_path, clip_model, args.coop, args.backbone)
            res = run_protodcs(current_cfg, test_loader, clip_model, clip_weights, dataset_name, known_indices)
            results_for_seed.append(res)

        seed_summary = {
            "seed": seed,
            "csid_acc": float(np.mean([r[6] for r in results_for_seed])),
            "overall_acc": float(np.mean([r[0] for r in results_for_seed])),
            "auroc": float(np.mean([r[3] * 100.0 for r in results_for_seed])),
            "fpr95": float(np.mean([r[4] * 100.0 for r in results_for_seed])),
            "oscr": float(np.mean([r[5] * 100.0 for r in results_for_seed])),
            "ece": float(np.mean([r[8] for r in results_for_seed])),
        }
        seed_summaries.append(seed_summary)
        print(
            f"\n--- Seed {seed} Mean ({dataset_group_tag}) ---\n"
            f"csID Acc: {seed_summary['csid_acc']:.2f}% | AUROC: {seed_summary['auroc']:.2f}% | "
            f"FPR95: {seed_summary['fpr95']:.2f}% | OSCR: {seed_summary['oscr']:.2f}% | "
            f"ECE: {seed_summary['ece']:.4f}"
        )

    if len(seed_summaries) > 1:
        print(f"\n=== Multi-Seed Summary across {args.seeds} ({dataset_group_tag}) ===")
        for key, label in [
            ("csid_acc", "csID Acc (%)"),
            ("auroc", "AUROC (%)"),
            ("fpr95", "FPR95 (%)"),
            ("oscr", "OSCR (%)"),
            ("ece", "ECE"),
        ]:
            vals = np.asarray([s[key] for s in seed_summaries], dtype=np.float64)
            print(f"{label:14s}: {np.mean(vals):.2f} +/- {np.std(vals, ddof=0):.2f}")


if __name__ == "__main__":
    main()
