# =============================================================================
# Imports
# =============================================================================
import random
import argparse
from tqdm import tqdm
from copy import deepcopy
import os
import torch
import torch.nn.functional as F
import torch.nn as nn
from info_nce import InfoNCE # For alignment loss calculation
import numpy as np
import math
from collections import deque
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score, roc_curve
import yaml
from sklearn import metrics
import clip
from utils import * 

# =============================================================================
# Argument Parsing
# =============================================================================
def get_arguments():
    """Parses command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', required=True, help='Settings file (yaml) or directory for dataset-specific configs.')
    parser.add_argument('--wandb-log', dest='wandb', action='store_true', help='Log results to Weights & Biases.')
    parser.add_argument('--datasets', dest='datasets', type=str, required=True, help="Datasets (e.g., I/A/V/R/S or ood1/ood2). Separated by '/'.")
    parser.add_argument('--data-root', dest='data_root', type=str, default='./dataset/', help='Path to datasets.')
    parser.add_argument('--backbone', dest='backbone', type=str, choices=['RN50', 'ViT-B/16', 'SigLIP', 'OpenCLIP'], required=True, help='CLIP backbone.')
    parser.add_argument('--coop', dest='coop', action='store_true', help='Use CoOp weights for initialization.')
    parser.add_argument('--optuna_mode', type=int, choices=[0, 1], default=None,
                        help='Optuna mode: 0 for individual dataset optimization/evaluation, 1 for multi-dataset average optimization. Default: None (no Optuna).')
    parser.add_argument('--resume', type=str, default=None, help='Path to Optuna study checkpoint (.pkl).')
    args = parser.parse_args()
    return args
        
# =============================================================================
# Helper Function Definitions
# =============================================================================
def calculate_edl_metrics_robust(logits):
    """
    Calculates metrics based on a robust Evidential Deep Learning framework.
    It permanently uses the ReLU-based evidence calculation (LogTokU-style).

    Args:
        logits (torch.Tensor): The output logits from the model.

    Returns:
        dict: A dictionary containing:
              'aleatoric_uncertainty' (AU): The entropy of the belief distribution.
              'epistemic_uncertainty' (EU): The model's robust cognitive uncertainty.
    """
    # Handle empty or invalid input
    if not isinstance(logits, torch.Tensor) or logits.numel() == 0 or logits.size(-1) == 0:
        device = logits.device if isinstance(logits, torch.Tensor) else 'cpu'
        return {
            'aleatoric_uncertainty': torch.tensor(0.0, device=device),
            'epistemic_uncertainty': torch.tensor(1.0, device=device) # Max uncertainty
        }

    K = logits.size(-1)
    if K == 0:
        return {
            'aleatoric_uncertainty': torch.tensor(0.0, device=logits.device),
            'epistemic_uncertainty': torch.tensor(1.0, device=logits.device)
        }

    # --- Step 1: Calculate Evidence using the robust ReLU method ---
    evidence = F.relu(logits)
    alpha = evidence + 1

    # --- Step 2: Calculate Dirichlet Strength (S) and Epistemic Uncertainty (EU) ---
    S = alpha.sum(dim=-1, keepdim=True)
    S = torch.clamp(S, min=1e-9) # Prevent division by zero

    epistemic_uncertainty = K / S # This is the robust EU
    epistemic_uncertainty = torch.clamp(epistemic_uncertainty.squeeze(), min=1e-10) # 确保是1D
    uncertainty_entropy = -epistemic_uncertainty * torch.log(epistemic_uncertainty)

    # --- Step 3: Calculate Beliefs and Aleatoric Uncertainty (AU as belief entropy) ---
    belief = evidence / S
    belief_clamped = torch.clamp(belief, min=1e-10) # for numerical stability
    aleatoric_uncertainty = -torch.sum(belief_clamped * torch.log(belief_clamped), dim=-1)
    total_entropy = aleatoric_uncertainty + uncertainty_entropy

    max_entropy_val = K + 1
    if max_entropy_val > 1:
        max_entropy = torch.log(torch.tensor(max_entropy_val, dtype=torch.float, device=logits.device))
        if max_entropy > 1e-9:
            total_entropy = total_entropy / max_entropy
            aleatoric_uncertainty = aleatoric_uncertainty / max_entropy

    return {
        'total_entropy': total_entropy.mean(),
        'aleatoric_uncertainty': aleatoric_uncertainty.mean(),
        'epistemic_uncertainty': epistemic_uncertainty.mean()
    }

def get_true_labels(dataset, shuffle_indices=None):
    labels = []
    for idx in range(len(dataset)):
        label = dataset[idx][1]
        if isinstance(label, torch.Tensor):
            labels.append(label.item())
        elif isinstance(label, (int, np.integer)):
            labels.append(int(label))
        else:
            raise ValueError(f"Unexpected label type at index {idx}: {type(label)}")
    labels = np.array(labels)
    if shuffle_indices is not None:
        inverse_indices = np.argsort(shuffle_indices)
        labels = labels[inverse_indices]
    return labels

# Wrapper function for InfoNCE loss calculation
def InfoNCELoss(A, B):
    """Calculates InfoNCE loss."""
    loss_func = InfoNCE(temperature=0.01, reduction='mean') # Temp can be configurable
    return loss_func(A, B)

# Function to update the positive sample cache
def update_cache(cache, pred, features_loss, shot_capacity, similarity_threshold=0.9):
    with torch.no_grad():
        item_to_cache = [features_loss[0].squeeze(), features_loss[1]]
        new_feature_gpu = features_loss[0].squeeze()  # [FeatureDim]
        new_logits_gpu = features_loss[1]
        new_loss = calculate_edl_metrics_robust(new_logits_gpu)['aleatoric_uncertainty']

        if pred not in cache:
            cache[pred] = []
        if len(cache[pred]) < shot_capacity:
            cache[pred].append(item_to_cache)
            return cache

        cached_features = [item[0].squeeze() for item in cache[pred] if isinstance(item[0], torch.Tensor)]
        cached_logits = [item[1] for item in cache[pred] if isinstance(item[1], torch.Tensor)]
        if not cached_features:
            return cache

        cached_features_tensor = torch.stack(cached_features, dim=0)  # [NumItems, FeatureDim]
        cached_losses = torch.tensor([calculate_edl_metrics_robust(logit)['aleatoric_uncertainty'] for logit in cached_logits], device=new_feature_gpu.device)

        similarities = F.cosine_similarity(new_feature_gpu.unsqueeze(0), cached_features_tensor, dim=1)

        higher_loss_mask = cached_losses >= new_loss
        lower_loss_mask = ~higher_loss_mask

        if higher_loss_mask.any():
            max_sim_higher = similarities[higher_loss_mask].max()
            max_sim_higher_idx = similarities[higher_loss_mask].argmax() if higher_loss_mask.sum() > 0 else None
            if max_sim_higher_idx is not None and max_sim_higher >= similarity_threshold:
                cache[pred][max_sim_higher_idx] = item_to_cache
                return cache
        if lower_loss_mask.any() and similarities[lower_loss_mask].max() >= similarity_threshold:
            return cache
        if cached_losses.numel() > 0:
            target_idx = cached_losses.argmax()
            cache[pred][target_idx] = item_to_cache

        return cache

def cache_key_value(image_features, cache, alpha, beta, clip_weights):
    with torch.no_grad():
        if not cache:
            return (torch.empty((image_features.shape[1], 0), device=image_features.device, dtype=image_features.dtype),
                    torch.empty((0, clip_weights.size(1)), device=image_features.device, dtype=torch.half), [])

        class_indices = sorted(cache.keys())
        valid_classes = [idx for idx in class_indices if cache[idx]]
        if not valid_classes:
            return (torch.empty((image_features.shape[1], 0), device=image_features.device, dtype=image_features.dtype),
                    torch.empty((0, clip_weights.size(1)), device=image_features.device, dtype=torch.half), [])

        all_features = []
        for class_idx in valid_classes:
            valid_features = [item[0].squeeze() for item in cache[class_idx] if isinstance(item[0], torch.Tensor)]
            if valid_features:
                stacked_features = torch.stack(valid_features, dim=0)  # [NumItems, FeatureDim]
                if stacked_features.dim() != 2:
                    print(f"Warning: Invalid feature shape in cache for class {class_idx}: {stacked_features.shape}")
                    continue
                all_features.append(stacked_features)

        if not all_features:
            return (torch.empty((image_features.shape[1], 0), device=image_features.device, dtype=image_features.dtype),
                    torch.empty((0, clip_weights.size(1)), device=image_features.device, dtype=torch.half), [])

        class_keys = [torch.mean(features, dim=0, keepdim=True).squeeze(0) for features in all_features]  # 确保 [FeatureDim]
        if class_keys:
            cache_keys = torch.stack(class_keys, dim=0)  # [NumCachedClasses, FeatureDim]
            cache_keys = cache_keys.permute(1, 0)  # [FeatureDim, NumCachedClasses]
        else:
            cache_keys = torch.empty((image_features.shape[1], 0), device=image_features.device, dtype=image_features.dtype)

        cache_values = F.one_hot(torch.tensor(valid_classes, device=image_features.device),
                                num_classes=clip_weights.size(1)).half()

        return cache_keys, cache_values, valid_classes

# Function to compute logits based on positive cache affinity
def compute_cache_logits(image_features, cache_keys, cache_values, alpha, beta, clip_weights):
    """Computes logits based on affinity to positive cache keys."""
    # Handle case where no cache keys exist
    if cache_keys.numel() == 0 or cache_keys.shape[1] == 0:
        batch_size = image_features.shape[0]; num_classes = clip_weights.shape[1]
        return torch.zeros((batch_size, num_classes), device=image_features.device, dtype=image_features.dtype)

    # Calculate affinity: [BatchSize, FeatureDim] @ [FeatureDim, NumCachedClasses] -> [BatchSize, NumCachedClasses]
    affinity = image_features @ cache_keys

    # Check shape consistency before calculating logits
    # cache_values shape should be [NumCachedClasses, NumTotalClasses]
    if affinity.shape[1] != cache_values.shape[0]:
         print(f"Warning: Shape mismatch for cache logits. Affinity: {affinity.shape}, Values: {cache_values.shape}")
         batch_size = image_features.shape[0]; num_classes = clip_weights.shape[1]
         return torch.zeros((batch_size, num_classes), device=image_features.device, dtype=image_features.dtype)

    # Calculate cache logits: exp(...) @ cache_values -> [BatchSize, NumTotalClasses]
    cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
    return alpha * cache_logits

# =============================================================================
# Network Modules
# =============================================================================
class TextResidue(nn.Module):
    """Adds a learnable residual to text features (CLIP weights)."""
    def __init__(self, clip_weights):
        super(TextResidue, self).__init__()
        self.feat_dim, self.cate_num = clip_weights.shape
        # Initialize residual on CUDA, assuming half precision
        self.residual = nn.Parameter(torch.zeros([self.feat_dim, self.cate_num], dtype=torch.half, device='cuda'), requires_grad=True)

    def forward(self, x):
        # Add residual and re-normalize
        new_clip_weights = x.clone() + self.residual # Use clone to avoid modifying original weights inplace
        new_clip_weights = F.normalize(new_clip_weights, dim=0) # Normalize along feature dimension
        return new_clip_weights

class PositiveCacheResidue(nn.Module):
    """Adds a learnable residual to positive cache keys."""
    def __init__(self, pos_cache_keys):
        super(PositiveCacheResidue, self).__init__()
        # Initialize only if valid cache keys are provided
        if isinstance(pos_cache_keys, torch.Tensor) and pos_cache_keys.ndim == 2 and pos_cache_keys.shape[1] > 0:
            self.feat_dim, self.cache_size = pos_cache_keys.shape
            # Initialize residual parameter
            self.residual = nn.Parameter(torch.zeros([self.feat_dim, self.cache_size], dtype=torch.half, device='cuda'), requires_grad=True)
        else:
            # Inactive state if keys are invalid or empty
            # print(f"Warning: Invalid pos_cache_keys for PositiveCacheResidue. Module inactive.")
            self.feat_dim, self.cache_size = 0, 0
            # Register as buffer to avoid issues with state_dict/optimizer
            self.register_buffer('residual', torch.zeros([0, 0], dtype=torch.half, device='cuda'), persistent=False)

    def forward(self, x):
        # Check if module is active and input shape matches
        if self.cache_size == 0 or not isinstance(self.residual, nn.Parameter) or x.shape[1] != self.cache_size:
            return x # Return input unchanged

        # Add residual and re-normalize
        new_pos_cache_keys = x.clone() + self.residual
        new_pos_cache_keys = F.normalize(new_pos_cache_keys, dim=0) # Normalize along feature dimension
        return new_pos_cache_keys

class SmoothCrossEntropy(nn.Module):
    """Implements Cross Entropy with Label Smoothing."""
    def __init__(self, alpha=0.0):
        super(SmoothCrossEntropy, self).__init__()
        self.alpha = alpha # Smoothing factor

    def forward(self, logits, labels):
        num_classes = logits.shape[-1]
        if num_classes == 0: return torch.tensor(0.0, device=logits.device) # Handle no classes case

        alpha_div_k = self.alpha / num_classes
        # Create smoothed target probabilities
        target_probs = F.one_hot(labels, num_classes=num_classes).float() * (1. - self.alpha) + alpha_div_k
        # Calculate cross entropy loss using log_softmax for numerical stability
        loss = -(target_probs * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
        return loss.mean() # Return mean loss over the batch

# =============================================================================
# ECE Calculation Function
# =============================================================================
def calculate_ece(preds, confs, labels, n_bins=15):
    """
    Calculates the Expected Calibration Error (ECE).

    Args:
        preds (list or np.array): List of predicted labels.
        confs (list or np.array): List of confidence scores for the predictions.
        labels (list or np.array): List of true labels.
        n_bins (int): Number of bins to use for ECE calculation.

    Returns:
        float: The calculated ECE value.
    """
    preds = np.array(preds)
    confs = np.array(confs)
    labels = np.array(labels)

    if len(preds) == 0:
        return 0.0

    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples that fall into the current bin
        in_bin = (confs > bin_lower) & (confs <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            # Calculate accuracy of the bin
            accuracy_in_bin = np.mean(preds[in_bin] == labels[in_bin])
            # Calculate average confidence of the bin
            avg_confidence_in_bin = np.mean(confs[in_bin])
            # Add to ECE
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece

# =============================================================================
# OSCR-AU function
# =============================================================================
def get_oscr_au(score_ind, score_ood, pred, y_ind):
    """
    Calculates the Area Under the Correct Classification Rate vs. False Positive Rate Curve (OSCR-AU).
    This is a corrected version aligned with the conceptual goal of UniEnt's metric.
    
    Args:
        score_ind (list or np.array): OOD scores for in-distribution samples. 
                                      IMPORTANT: Assumes HIGHER score means MORE OOD-like.
        score_ood (list or np.array): OOD scores for out-of-distribution samples.
        pred (list or np.array): Predicted labels for in-distribution samples.
        y_ind (list or np.array): True labels for in-distribution samples.
    """
    score_ind = np.array(score_ind)
    score_ood = np.array(score_ood)
    pred = np.array(pred)
    y_ind = np.array(y_ind)

    # Check for empty inputs, which would lead to errors
    if len(score_ind) == 0 or len(score_ood) == 0:
        return 0.0

    # Combine all scores to define the thresholds we will iterate over
    all_scores = np.concatenate([score_ind, score_ood])
    # Get unique thresholds, sorted from high to low. Add a point beyond max for the (0,0) point.
    thresholds = np.unique(all_scores)
    thresholds = np.append(thresholds, thresholds.max() + 1)
    thresholds = np.sort(thresholds)[::-1] # Sort descending

    # Lists to store the points on the CCR vs FPR curve
    ccr_values = []
    fpr_values = []

    # Get total number of ID samples for CCR calculation
    num_id_samples = len(score_ind)

    # UniEnt's FPR definition: OOD samples misclassified as ID
    # Our score: HIGHER = MORE OOD. So "predicted as ID" means score is LOW.
    # Therefore, we check `score_ood < t`.
    num_ood_samples = len(score_ood)

    for t in thresholds:
        # Calculate CCR: ID samples correctly classified AND predicted as ID
        # Predicted as ID means score < t
        correctly_classified_mask = (pred == y_ind)
        predicted_as_id_mask = (score_ind < t)
        ccr = np.sum(correctly_classified_mask & predicted_as_id_mask) / num_id_samples
        ccr_values.append(ccr)

        # Calculate FPR: OOD samples misclassified as ID
        # Predicted as ID means score < t
        fpr = np.sum(score_ood < t) / num_ood_samples
        fpr_values.append(fpr)
    
    # Ensure the curve starts at (0,0) and is monotonic
    # We can use sklearn.metrics.auc which handles this robustly.
    # The x-axis is FPR, y-axis is CCR.
    oscr_au = metrics.auc(fpr_values, ccr_values)
    
    # The value should be between 0 and 1.
    return oscr_au

# =============================================================================
# Main Test Function (run_protodcs) - MODIFIED
# =============================================================================
def run_protodcs(cfg, loader, clip_model, clip_weights, dataset_name, known_indices):
    """Runs the test-time adaptation and evaluation using Sliding Window GMM-os with Optimization Scheme A."""
    # Modern way for autocast, enables only if CUDA is available
    with torch.amp.autocast(device_type='cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
        # --- Start: Initializations ---
        pos_cache = {}
        visual_buffer = {}
        correct_predictions_total = 0
        total_samples_processed = 0
        total_id_samples = 0
        total_ood_samples = 0
        csid_acc = 0
        ood_fp = 0
        ood_fn = 0
        K_known = clip_weights.size(1) # Number of known classes

        # --- Data Collection ---
        collected_is_known = [] # For true known/unknown status of all samples (0 or 1)
        collected_os_scores_final = [] # For final OS scores (after TTA) of all samples

        collected_os_scores_ind_final = []
        collected_os_scores_ood_final = []
        collected_preds_ind_final = []
        collected_true_labels_ind_final = []

        # --- ece calculation collections ---
        collected_preds_for_ece = []
        collected_confs_for_ece = []
        collected_labels_for_ece = []


        # --- Start: Config Loading ---
        pos_cfg = cfg.get('positive', {})
        lr_cfg = cfg.get('learning_rate', {})
        strategy_cfg = cfg.get('strategy_params', {})
        scenario = cfg.get('scenario_type', 'open-set')
        is_open_set_scenario = (scenario == 'open-set')
        print(f"Running in SCENARIO: {'Open-Set' if is_open_set_scenario else 'Close-Set'}")

        pos_params = {
            'shot_capacity': pos_cfg.get('shot_capacity', 5),
            'alpha': pos_cfg.get('alpha', 0.5),
            'beta': pos_cfg.get('beta', 8.0)
        }

        similarity_threshold = strategy_cfg.get('similarity_threshold', 0.9)
        come_tau = strategy_cfg.get('come_tau', 1.0)
        dynamic_threshold_base = strategy_cfg.get('dynamic_threshold_base', 0.1)
        align_threshold = strategy_cfg.get('align_threshold', 0.5)
        max_buffer_per_class = strategy_cfg.get('max_buffer_per_class', 4)
        buffer_limit = strategy_cfg.get('buffer_limit', 100)
        global_update_threshold_factor = strategy_cfg.get('global_update_threshold_factor', 0.1)

        # Sliding Window GMM-os Parameters
        window_size = strategy_cfg.get('window_size_C', 500) # from your log
        min_samples_for_gmm = strategy_cfg.get('min_samples_for_gmm_C', 500) # from your log
        gmm_ood_probability_threshold = strategy_cfg.get('gmm_ood_probability_threshold', 0.5)
        initial_os_threshold_C_fallback = strategy_cfg.get('initial_os_threshold_C_fallback', 0.76)
        gmm_convergence_tol = strategy_cfg.get('gmm_convergence_tol', 1e-05) # from your log
        gmm_n_init = strategy_cfg.get('gmm_n_init', 3)

        # Parameters for Dynamic Thresholds A and B
        initial_conservative_os_threshold_A_fallback = strategy_cfg.get('initial_thresh_A_fallback', 0.05)
        initial_ood_detection_threshold_B_fallback = strategy_cfg.get('initial_thresh_B_fallback', 0.3)
        current_dynamic_threshold_A = initial_conservative_os_threshold_A_fallback
        current_dynamic_threshold_B = initial_ood_detection_threshold_B_fallback
        percentile_A_dynamic = strategy_cfg.get('percentile_A_dynamic', 1)
        p_ID_estimate_for_B = strategy_cfg.get('p_ID_estimate_for_B', 0.05)
        dynamic_thresh_AB_window_size = strategy_cfg.get('dynamic_thresh_AB_window_size', 200)
        min_samples_for_dynamic_AB = strategy_cfg.get('min_samples_for_dynamic_AB', 100)
        update_AB_every_n_steps = strategy_cfg.get('update_AB_every_n_steps', 10)
        # --- End: Config Loading ---

        # --- Start: Global Weights and State / Sliding Window Init ---
        clip_weights_global = clip_weights.clone()
        num_avg = 0
        total_steps = len(loader)
        pos_cache_residue = None
        os_scores_window_for_C = deque(maxlen=window_size)
        current_dynamic_os_threshold_C = initial_os_threshold_C_fallback
        last_valid_dynamic_threshold_C = initial_os_threshold_C_fallback
        gmm_C_model = None
        gmm_refit_interval = strategy_cfg.get('gmm_refit_interval', 100)
        samples_since_last_gmm_refit = 0
        gmm_fit_counter = 0
        initial_os_scores_window_for_AB = deque(maxlen=dynamic_thresh_AB_window_size)
        # --- End: Global Weights and State / Sliding Window Init ---


        # === Start: Main Processing Loop ===
        for i, (images, target) in enumerate(tqdm(loader, desc=f'Testing {dataset_name} (Scheme A)')):

            total_samples_processed += 1
            true_label = target.item()
            is_known_sample_bool = true_label in known_indices # Boolean for logic
            is_known_sample_int = 1 if is_known_sample_bool else 0

            if is_known_sample_bool:
                total_id_samples += 1
            else:
                total_ood_samples += 1

            # --- 【1】MODIFIED: Get Initial Predictions and Calculate INITIAL OS_SCORE ---
            clip_weights_local_initial = clip_weights_global.clone().detach()
            initial_image_features, initial_logits_for_cache, initial_pred_known_index, os_score_final = get_clip_logits(images, clip_model, clip_weights_local_initial)

            initial_feature_for_sim = initial_image_features.squeeze(0) # Assumes batch size 1 from get_clip_logits output
            initial_cos_sim_text = F.cosine_similarity(initial_feature_for_sim.unsqueeze(0), clip_weights_local_initial.T, dim=1)
            initial_max_cos_sim_text, _ = initial_cos_sim_text.max(dim=0)

            # Prepare image_features for cache_key_value call (it expects [Batch, Dim])
            image_features_for_cache_interaction = initial_image_features # Already [1, D] from get_clip_logits
            if image_features_for_cache_interaction.ndim == 1: # Should not happen if get_clip_logits returns [1,D]
                image_features_for_cache_interaction = image_features_for_cache_interaction.unsqueeze(0)

            os_score_initial_tensor = 1.0 - initial_max_cos_sim_text

            os_score_initial = os_score_initial_tensor.item()
            
            # Accumulate for overall and periodic plotting
            collected_is_known.append(is_known_sample_int) # Use the 0/1 integer version

            # --- Update Window and Calculate Dynamic Thresholds A and B ---
            if is_open_set_scenario: # Dynamic A & B enabled (can be made configurable if needed)
                if np.isfinite(os_score_initial):
                    initial_os_scores_window_for_AB.append(os_score_initial)

                if (i + 1) % update_AB_every_n_steps == 0 and len(initial_os_scores_window_for_AB) >= min_samples_for_dynamic_AB:
                    window_data_AB_np = np.array(initial_os_scores_window_for_AB)
                    window_data_AB_np_finite = window_data_AB_np[np.isfinite(window_data_AB_np)]

                    if window_data_AB_np_finite.size >= min_samples_for_dynamic_AB:
                        try:
                            current_dynamic_threshold_A = np.percentile(window_data_AB_np_finite, percentile_A_dynamic)
                        except IndexError:
                            current_dynamic_threshold_A = initial_conservative_os_threshold_A_fallback
                        try:
                            sorted_scores_AB = np.sort(window_data_AB_np_finite)
                            idx_B = min(int(len(sorted_scores_AB) * p_ID_estimate_for_B), len(sorted_scores_AB) - 1)
                            current_dynamic_threshold_B = sorted_scores_AB[idx_B]
                        except IndexError:
                            current_dynamic_threshold_B = initial_ood_detection_threshold_B_fallback
                    else:
                        current_dynamic_threshold_A = initial_conservative_os_threshold_A_fallback
                        current_dynamic_threshold_B = initial_ood_detection_threshold_B_fallback
            # --- END 【1】MODIFIED ---

            # --- 【2】MODIFIED: Conditional Initial Positive Cache Update ---
            # pos_params dictionary is already defined earlier
            if pos_cfg.get('enabled', False):
                should_update_cache_os_A_check = True # Default for close-set (always pass this check)
                if is_open_set_scenario:
                    should_update_cache_os_A_check = (os_score_initial < current_dynamic_threshold_A)
                if should_update_cache_os_A_check:
                    update_cache(pos_cache, initial_pred_known_index, [initial_image_features, initial_logits_for_cache],
                                 pos_params['shot_capacity'], similarity_threshold=similarity_threshold)

                # Prepare features for cache_key_value, ensuring it's [Batch, Dim]
                if initial_image_features.ndim == 1: 
                    image_features_for_cache_prep = initial_image_features.unsqueeze(0)
                else: 
                    image_features_for_cache_prep = initial_image_features
                
                pos_cache_keys, pos_cache_values, all_classes_in_cache = cache_key_value(
                    image_features_for_cache_prep, pos_cache,
                    pos_params['alpha'], pos_params['beta'],
                    clip_weights # Using original full clip_weights from function args
                )

                if pos_cache_keys.numel() > 0 and pos_cache_keys.shape[1] > 0:
                    if pos_cache_residue is None or pos_cache_residue.cache_size != pos_cache_keys.shape[1]:
                        pos_cache_residue = PositiveCacheResidue(pos_cache_keys)
                else:
                    pos_cache_residue = None

            else:
                 pos_cache_keys, pos_cache_values, all_classes_in_cache, pos_cache_residue = None, None, [], None
            # --- END 【2】MODIFIED ---

            # --- 【3】MODIFIED: Online Optimization with Conditional Loss ---
            clip_weights_local_for_opt = clip_weights_global.clone().detach()
            text_residue = TextResidue(clip_weights_local_for_opt)

            steps = 1 # Typically 1 step of optimization per sample
            for _ in range(steps):
                text_residue.train()
                if pos_cfg.get('enabled', False) and pos_cache_residue is not None and pos_cache_residue.cache_size > 0 and isinstance(pos_cache_residue.residual, nn.Parameter):
                    pos_cache_residue.train()

                # --- A. Recalculate logits with trainable components ---
                new_clip_weights_opt = text_residue(clip_weights_local_for_opt)
                final_logits_opt = 100. * initial_image_features @ new_clip_weights_opt

                if pos_cfg.get('enabled', False) and pos_cache_keys is not None and pos_cache_values is not None and pos_cache_residue is not None and pos_cache_residue.cache_size > 0:
                    if pos_cache_residue.cache_size == pos_cache_keys.shape[1] and isinstance(pos_cache_residue.residual, nn.Parameter):
                        new_pos_cache_keys_opt = pos_cache_residue(pos_cache_keys)
                        # Ensure image_features_batch_opt is [Batch, Dim]
                        if initial_image_features.ndim == 1: 
                            image_features_batch_opt = initial_image_features.unsqueeze(0)
                        else: 
                            image_features_batch_opt = initial_image_features
                        final_logits_opt += compute_cache_logits(image_features_batch_opt, new_pos_cache_keys_opt, pos_cache_values, pos_params['alpha'], pos_params['beta'], clip_weights)

                norm_final_opt = torch.norm(final_logits_opt, p=2, dim=-1, keepdim=True)
                final_logits_opt = final_logits_opt / torch.clamp(norm_final_opt, min=1e-8) * norm_final_opt.detach() * max(come_tau, 1e-6)

                # --- B. Calculate Uncertainties and Make Decisions ---
                edl_metrics = calculate_edl_metrics_robust(final_logits_opt)
                # au = edl_metrics['aleatoric_uncertainty']
                # eu = edl_metrics['epistemic_uncertainty']
                total = edl_metrics['total_entropy']

                # OOD/ID Decision Logic
                is_ood = is_open_set_scenario and (os_score_initial >= current_dynamic_threshold_B)

                # --- C. Build the Loss based on the decision ---
                loss_components = []

                if not is_ood:
                    # 1. Confidence Loss (minimize aleatoric uncertainty)
                    loss_confidence = total
                    loss_components.append(loss_confidence * lr_cfg.get('w_confidence', 1.0))

                    # 2. Alignment Loss (InfoNCE between cache and text prototypes)
                    if pos_cfg.get('enabled', False) and pos_cache_keys is not None and pos_cache_values is not None and pos_cache_residue is not None and pos_cache_residue.cache_size > 0 and all_classes_in_cache: # `all_classes_in_cache` check
                        if pos_cache_residue.cache_size == pos_cache_keys.shape[1] and isinstance(pos_cache_residue.residual, nn.Parameter):
                            if 'new_pos_cache_keys_opt' not in locals() or new_pos_cache_keys_opt is None:
                                new_pos_cache_keys_opt = pos_cache_residue(pos_cache_keys) # Ensure it's defined
                            if all_classes_in_cache: # Redundant check if previous line ensures it
                                try:
                                    text_weights_for_align = new_clip_weights_opt[:, all_classes_in_cache]
                                    if new_pos_cache_keys_opt.shape[1] == text_weights_for_align.shape[1] and new_pos_cache_keys_opt.shape[1] > 0:
                                        image2text_loss = InfoNCELoss(new_pos_cache_keys_opt.T, text_weights_for_align.T)
                                except IndexError: pass # Catch potential index errors if all_classes_in_cache is out of sync
                        if 'image2text_loss' in locals():
                            loss_components.append(image2text_loss * lr_cfg.get('w_alignment', 0.32))

                if loss_components:
                    loss = sum(loss_components)
        
                    if loss.requires_grad and loss.item() > 0:
                        optimizer_params_list = [{'params': text_residue.parameters(), 'lr': lr_cfg.get('text', 1e-4), 'eps': 1e-3, 'weight_decay': 1e-1}]
                        if pos_cfg.get('enabled', False) and pos_cache_residue is not None and pos_cache_residue.cache_size > 0:
                            if pos_cache_residue.cache_size == pos_cache_keys.shape[1] and isinstance(pos_cache_residue.residual, nn.Parameter):
                                optimizer_params_list.append({'params': pos_cache_residue.parameters(), 'lr': lr_cfg.get('image', 1e-4), 'eps': 1e-3, 'weight_decay': 1e-1})

                        optimizer = torch.optim.AdamW(optimizer_params_list)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
            # --- END 【3】MODIFIED ---

            # --- 【4】MODIFIED: Get Final Predictions and FINAL OS_SCORE ---
            text_residue.eval()
            if pos_cfg.get('enabled', False) and pos_cache_residue is not None: pos_cache_residue.eval()

            with torch.no_grad():
                eval_clip_weights_final = text_residue(clip_weights_local_for_opt)
                eval_clip_logits_base_final = 100. * initial_image_features @ eval_clip_weights_final
                eval_final_logits_combined = eval_clip_logits_base_final.clone()

                if pos_cfg.get('enabled', False) and pos_cache_keys is not None and pos_cache_values is not None and pos_cache_residue is not None and pos_cache_residue.cache_size > 0:
                    if pos_cache_residue.cache_size == pos_cache_keys.shape[1] and isinstance(pos_cache_residue.residual, nn.Parameter):
                        eval_pos_cache_keys_final = pos_cache_residue(pos_cache_keys)
                        if initial_image_features.ndim == 1: 
                            eval_image_features_batch_final = initial_image_features.unsqueeze(0)
                        else: 
                            eval_image_features_batch_final = initial_image_features
                        eval_final_logits_combined += compute_cache_logits(eval_image_features_batch_final, eval_pos_cache_keys_final, pos_cache_values, pos_params['alpha'], pos_params['beta'], clip_weights)

                norm_eval_final = torch.norm(eval_final_logits_combined, p=2, dim=-1, keepdim=True)
                eval_final_logits_combined = eval_final_logits_combined / torch.clamp(norm_eval_final, min=1e-8) * norm_eval_final.detach() * max(come_tau, 1e-6)

                final_feature_for_sim = initial_image_features.squeeze(0)
                final_cos_sim_text = F.cosine_similarity(final_feature_for_sim.unsqueeze(0), eval_clip_weights_final.T, dim=1)
                final_max_cos_sim_text, _ = final_cos_sim_text.max(dim=0)
                os_score_final_tensor = 1.0 - final_max_cos_sim_text # Original final OS score logic
                os_score_final = os_score_final_tensor.item()
            # --- END 【4】MODIFIED ---

            final_classification_pred_index_for_unient_acc = eval_final_logits_combined.topk(1, 1, True, True)[1].item()
            if is_known_sample_bool:  
                if true_label == final_classification_pred_index_for_unient_acc:
                    csid_acc += 1

                # ece calculation data collection
                final_probs = F.softmax(eval_final_logits_combined, dim=1)
                confidence, _ = torch.max(final_probs, dim=1)

                collected_preds_for_ece.append(final_classification_pred_index_for_unient_acc)
                collected_confs_for_ece.append(confidence.item())
                collected_labels_for_ece.append(true_label)

            # --- 【5】MODIFIED: OOD Detection using Sliding Window GMM and Conditional Post-Processing ---
            predicted_as_ood_final = False

            if is_open_set_scenario:
                if np.isfinite(os_score_final): # Only append finite scores to the window
                    os_scores_window_for_C.append(os_score_final)
                else:
                    # Handle non-finite os_score_final for open-set if necessary, e.g., treat as OOD or use fallback
                    print(f"Warning: Step {i}, Non-finite os_score_final ({os_score_final}) encountered in open-set mode. Applying fallback OOD prediction.")
                    pass
                samples_since_last_gmm_refit += 1

                # --- Start: GMM Refitting Logic ---
                if len(os_scores_window_for_C) >= min_samples_for_gmm and samples_since_last_gmm_refit >= gmm_refit_interval:
                    samples_since_last_gmm_refit = 0
                    gmm_fit_attempted_this_step = True
                    gmm_fit_successful_this_step = False
                    try:
                        window_data_C = np.array(os_scores_window_for_C).reshape(-1, 1)
                        finite_mask_C = np.isfinite(window_data_C).flatten()
                        if np.sum(finite_mask_C) >= min_samples_for_gmm:
                            window_data_finite_C = window_data_C[finite_mask_C]
                            if window_data_finite_C.size >= 2: # GMM needs at least 2 samples
                                temp_gmm_for_fitting = GaussianMixture(n_components=2, random_state=0, n_init=gmm_n_init, tol=gmm_convergence_tol, reg_covar=1e-6)
                                temp_gmm_for_fitting.fit(window_data_finite_C)
                                if temp_gmm_for_fitting.converged_:
                                    gmm_C_model = temp_gmm_for_fitting
                                    means_C_from_fit = gmm_C_model.means_.flatten()
                                    if len(means_C_from_fit) == 2:
                                        dynamic_threshold_C_candidate = (means_C_from_fit[0] + means_C_from_fit[1]) / 2.0
                                        current_dynamic_os_threshold_C = dynamic_threshold_C_candidate
                                        last_valid_dynamic_threshold_C = current_dynamic_os_threshold_C
                                        gmm_fit_successful_this_step = True
                                        gmm_fit_counter += 1
                    except Exception as e: # Catch any GMM fitting error
                        # print(f"GMM fitting error at step {i}: {e}") # Optional: for debugging
                        pass # Keep using the last valid threshold
                    if gmm_fit_attempted_this_step and not gmm_fit_successful_this_step:
                        current_dynamic_os_threshold_C = last_valid_dynamic_threshold_C
                else: # Not enough samples or not time to refit
                    current_dynamic_os_threshold_C = last_valid_dynamic_threshold_C # Use last valid or fallback
                # --- End: GMM Refitting Logic ---

            # --- Start: OOD Prediction based on current sample ---
            if np.isfinite(os_score_final):
                if gmm_C_model is not None and hasattr(gmm_C_model, 'converged_') and gmm_C_model.converged_:
                    try:
                        current_sample_os_score_reshaped = np.array([[os_score_final]])
                        probabilities_current_sample = gmm_C_model.predict_proba(current_sample_os_score_reshaped)[0]
                        ood_component_index_in_proba = np.argmax(gmm_C_model.means_.flatten())
                        prob_is_ood_current_sample = probabilities_current_sample[ood_component_index_in_proba]
                        if prob_is_ood_current_sample > gmm_ood_probability_threshold:
                            predicted_as_ood_final = True
                    except Exception as e:
                        predicted_as_ood_final = os_score_final >= current_dynamic_os_threshold_C
                else:
                    predicted_as_ood_final = os_score_final >= current_dynamic_os_threshold_C
            else:
                print(f"Warning: Step {i}, os_score_final ({os_score_final}) is non-finite. Predicting as OOD by default for safety in open-set.")
                predicted_as_ood_final = True
            # --- End: OOD Prediction ---

            # Collect data for metrics (after final OOD prediction)
            if is_open_set_scenario:
                collected_os_scores_final.append(os_score_final)

            # ---START OF MODIFICATIONS FOR POST-PROCESSING ----
            if not predicted_as_ood_final: # If FINAL prediction is ID
                model_pred_known_index_final = eval_final_logits_combined.topk(1, 1, True, True)[1].item()
                if is_known_sample_bool: # If it's truly an ID sample
                    if true_label == model_pred_known_index_final:
                        correct_predictions_total += 1
                        
                # Visual buffer and global weight update logic (only for predicted ID samples)
                final_loss_for_buffer = calculate_edl_metrics_robust(eval_final_logits_combined)['aleatoric_uncertainty']
                dynamic_loss_thresh_for_buffer = dynamic_threshold_base * (1 - i / total_steps) + dynamic_threshold_base / 2
                if final_loss_for_buffer < dynamic_loss_thresh_for_buffer:
                    predicted_id_label_for_buffer = model_pred_known_index_final
                    if predicted_id_label_for_buffer in all_classes_in_cache:
                        cache_class_idx_buffer = all_classes_in_cache.index(predicted_id_label_for_buffer)
                        if 'eval_pos_cache_keys_final' in locals() and eval_pos_cache_keys_final is not None and \
                           cache_class_idx_buffer < eval_pos_cache_keys_final.shape[1]:
                            avg_feature_buffer = eval_pos_cache_keys_final[:, cache_class_idx_buffer] * 0.9 + initial_image_features.mean(dim=0) * 0.1
                            if predicted_id_label_for_buffer < eval_clip_weights_final.shape[1]:
                                 align_loss_buf_check = InfoNCELoss(avg_feature_buffer.unsqueeze(0), eval_clip_weights_final[:, predicted_id_label_for_buffer].unsqueeze(0))
                                 if align_loss_buf_check.item() < align_threshold:
                                     if predicted_id_label_for_buffer not in visual_buffer: visual_buffer[predicted_id_label_for_buffer] = []
                                     visual_buffer[predicted_id_label_for_buffer].append([avg_feature_buffer, eval_final_logits_combined])
                                     if len(visual_buffer[predicted_id_label_for_buffer]) >= max_buffer_per_class:
                                         valid_buf_items = [(vb_idx, item_vb) for vb_idx, item_vb in enumerate(visual_buffer[predicted_id_label_for_buffer]) if isinstance(item_vb[1], torch.Tensor)]
                                         if valid_buf_items:
                                            min_idx_vb_tuple = min(valid_buf_items, key=lambda x_vb: calculate_edl_metrics_robust(x_vb[1][1])['aleatoric_uncertainty'])
                                            best_feat_loss_vb = visual_buffer[predicted_id_label_for_buffer][min_idx_vb_tuple[0]]
                                            update_cache(pos_cache, predicted_id_label_for_buffer, best_feat_loss_vb,
                                                          pos_params['shot_capacity'], similarity_threshold=similarity_threshold)
                                            del visual_buffer[predicted_id_label_for_buffer][min_idx_vb_tuple[0]]
                # Global Weight Update
                if final_loss_for_buffer < global_update_threshold_factor:
                    num_avg += 1
                    clip_weights_global = clip_weights_global * (num_avg / (num_avg + 1)) + eval_clip_weights_final * (1 / (num_avg + 1))
            else: # Predicted as OOD (final decision)
                if not is_known_sample_bool: 
                    correct_predictions_total += 1

                ood_update_score = os_score_final - os_score_initial
                ood_update_value_threshold = cfg.get('strategy_params', {}).get('ood_update_value_threshold', 0.0005)
                if ood_update_score > ood_update_value_threshold:
                    beta_ood_update = cfg.get('strategy_params', {}).get('ood_update_rate', 0.05)
                    clip_weights_global += beta_ood_update * (eval_clip_weights_final - clip_weights_local_for_opt)
                    clip_weights_global = F.normalize(clip_weights_global, p=2, dim=0)
            # --- END 【5】MODIFIED Conditional Post-Processing ---

            if is_open_set_scenario:
                ood_fp += predicted_as_ood_final and is_known_sample_bool
                ood_fn += not predicted_as_ood_final and not is_known_sample_bool

            # Periodic buffer flush
            if pos_cfg.get('enabled', False) and i > 0 and (i + 1) % buffer_limit == 0 and visual_buffer:
                for id_pred_key_flush in list(visual_buffer.keys()): # Iterate over a copy of keys
                    if visual_buffer.get(id_pred_key_flush): # Check if key still exists
                         valid_flush_items = [(vf_idx, item_vf) for vf_idx, item_vf in enumerate(visual_buffer[id_pred_key_flush]) if isinstance(item_vf[1], torch.Tensor)]
                         if valid_flush_items:
                            min_idx_vf_tuple = min(valid_flush_items, key=lambda x_vf: calculate_edl_metrics_robust(x_vf[1][1])['aleatoric_uncertainty'])
                            best_feat_loss_vf = visual_buffer[id_pred_key_flush][min_idx_vf_tuple[0]]
                            update_cache(pos_cache, id_pred_key_flush, best_feat_loss_vf,
                                          pos_params['shot_capacity'], similarity_threshold=similarity_threshold)
                            del visual_buffer[id_pred_key_flush][min_idx_vf_tuple[0]]
                    if not visual_buffer.get(id_pred_key_flush): # Check again if empty after deletion
                        visual_buffer.pop(id_pred_key_flush, None)

            if is_known_sample_bool:
                collected_os_scores_ind_final.append(os_score_final)
                collected_preds_ind_final.append(final_classification_pred_index_for_unient_acc)
                collected_true_labels_ind_final.append(true_label)
            else:
                collected_os_scores_ood_final.append(os_score_final)

            # Console Log interval
            log_interval_console = 2000
            if i > 0 and (i + 1) % log_interval_console == 0 and total_samples_processed > 0:
                current_overall_acc = (100.0 * correct_predictions_total / total_samples_processed)
                current_csid_acc = 0.0
                if total_id_samples > 0:
                    current_csid_acc = (100.0 * csid_acc / total_id_samples)

                current_ece = 0.0
                if len(collected_preds_for_ece) > 0:
                    current_ece = calculate_ece(
                        collected_preds_for_ece,
                        collected_confs_for_ece,
                        collected_labels_for_ece
                    )

                print(f"\n---- Step {i+1} ({scenario.upper()}): Overall Acc: {current_overall_acc:.2f}% ({correct_predictions_total}/{total_samples_processed}) ----")
                print(f"---- Step {i+1} ({scenario.upper()}): csID Acc (UniEnt style): {current_csid_acc:.2f}% ({csid_acc}/{total_id_samples}) ----")
                print(f"---- Step {i+1} ({scenario.upper()}): ECE (on csID samples): {current_ece:.4f} ----")

                if is_open_set_scenario:
                    current_fpr_console = ood_fp / total_id_samples if total_id_samples > 0 else 0.0
                    current_fnr_console = ood_fn / total_ood_samples if total_ood_samples > 0 else 0.0
                    print(f"OOD Metrics - FPR: {current_fpr_console:.4f} ({ood_fp}/{total_id_samples}), FNR: {current_fnr_console:.4f} ({ood_fn}/{total_ood_samples})")
                    print(f"DynTh C: {current_dynamic_os_threshold_C:.4f} (GMM Fallback: {initial_os_threshold_C_fallback:.3f}), GMM fits: {gmm_fit_counter}")
                print(f"DynTh A(Cache): {current_dynamic_threshold_A:.3f} (Fallback: {initial_conservative_os_threshold_A_fallback:.3f}), "
                    f"DynTh B(Loss): {current_dynamic_threshold_B:.3f} (Fallback: {initial_ood_detection_threshold_B_fallback:.3f})")
        # === End: Main Processing Loop ===
                  
        # --- Calculate Final Metrics ---
        final_overall_acc = (100.0 * correct_predictions_total / total_samples_processed) if total_samples_processed > 0 else 0.0
        acc_csid_unient_style_final = (100.0 * csid_acc / total_id_samples) if total_id_samples > 0 else 0.0

        final_ece = 0.0
        if len(collected_preds_for_ece) > 0:
            final_ece = calculate_ece(
                collected_preds_for_ece,
                collected_confs_for_ece,
                collected_labels_for_ece
            )

        fpr_metric = 0.0
        fnr_metric = 0.0
        auroc_val = 1.0 # Ideal AUROC for a perfect non-OOD scenario (or N/A)
        fpr_at_95_tpr_val = 0.0 # Ideal FPR@TPR95 for a perfect non-OOD scenario (or N/A)
        oscr_val_au = 0.0
        if is_open_set_scenario:
            oscr_val_au = get_oscr_au(
                score_ind=collected_os_scores_ind_final,
                score_ood=collected_os_scores_ood_final,
                pred=collected_preds_ind_final,
                y_ind=collected_true_labels_ind_final
            )
            print(f"OSCR-AU (UniEnt style) calculated: {oscr_val_au:.4f}")
        else:
            acc_id_for_oscr_close_set = acc_csid_unient_style_final / 100.0
            oscr_val_au = math.sqrt(acc_id_for_oscr_close_set * 1.0) if acc_id_for_oscr_close_set >=0 else 0.0

        if is_open_set_scenario:
            fpr_metric = ood_fp / total_id_samples if total_id_samples > 0 else 0.0
            fnr_metric = ood_fn / total_ood_samples if total_ood_samples > 0 else 0.0

            y_true_ood = np.array(collected_is_known)
            y_scores_ood_for_auroc = np.array(collected_os_scores_final)

            if total_ood_samples > 0 and total_id_samples > 0 and len(np.unique(y_true_ood)) > 1 and len(y_scores_ood_for_auroc) == len(y_true_ood):
                try:
                    auroc_val = roc_auc_score(y_true_ood, -y_scores_ood_for_auroc)
                    fpr_roc, tpr_roc, _ = roc_curve(y_true_ood, -y_scores_ood_for_auroc, pos_label=1) # ID is positive class (1)
                    
                    if np.sum(tpr_roc >= 0.95) > 0:
                        fpr_at_95_tpr_val = fpr_roc[np.where(tpr_roc >= 0.95)[0][0]]
                    elif len(fpr_roc) > 0:
                        fpr_at_95_tpr_val = fpr_roc[-1]
                    else:
                        fpr_at_95_tpr_val = 1.0
                except ValueError as e:
                    print(f"Warning: Could not calculate AUROC/FPR@95TPR for {dataset_name}: {e}")
                    auroc_val = 0.0
                    fpr_at_95_tpr_val = 1.0
            elif not (total_ood_samples > 0 and total_id_samples > 0):
                print(f"Warning: Not calculating AUROC/FPR@95TPR for {dataset_name} as there are no OOD samples and/or no ID samples to compare against.")
        else:
            acc_id_for_oscr_close_set = acc_csid_unient_style_final / 100.0


        acc_csid_unient_style_final = (100.0 * csid_acc / total_id_samples) if total_id_samples > 0 else 0.0
        

        print(f"\n---- Final Results for {dataset_name} (Scheme A) ----")
        print(f"csID Accuracy (UniEnt style): {acc_csid_unient_style_final:.2f}%")
        print(f"Overall Accuracy: {final_overall_acc:.2f}%")
        print(f"ECE (on csID samples): {final_ece:.4f}")
        if is_open_set_scenario:
            print(f"ID vs OOD - FPR (ID as OOD): {fpr_metric:.4f}, FNR (OOD as ID): {fnr_metric:.4f}")
            print(f"AUROC (OOD detection): {auroc_val:.4f}")
            print(f"FPR@95TPR (ID detection): {fpr_at_95_tpr_val:.4f}")
            print(f"OSCR: {oscr_val_au:.4f}")
            print(f"Final Dynamic OS Threshold C: {current_dynamic_os_threshold_C:.4f}")
            print(f"Final Dynamic A (Cache): {current_dynamic_threshold_A:.3f} (Fallback: {initial_conservative_os_threshold_A_fallback:.3f}), "
                f"Final Dynamic B (Loss): {current_dynamic_threshold_B:.3f} (Fallback: {initial_ood_detection_threshold_B_fallback:.3f})")
            print(f"GMM fits for C: {gmm_fit_counter}")
        print("-" * (60 + len(dataset_name) + len(scenario)))

        raw_counts_for_aggregation = {
            'correct_total': correct_predictions_total,
            'processed_total': total_samples_processed,
            'id_total': total_id_samples,
            'ood_total': total_ood_samples,
            'fp_ood': ood_fp,
            'fn_ood': ood_fn,
            'csid_correct_unient_style_count': csid_acc,
            'is_known_list': collected_is_known, # Return all collected known labels
            'os_scores_final_list': collected_os_scores_final, # Return all collected final OS scores
        }
        return final_overall_acc, fpr_metric, fnr_metric, auroc_val, fpr_at_95_tpr_val, oscr_val_au, acc_csid_unient_style_final, raw_counts_for_aggregation, final_ece

# =============================================================================
# Main function (main) - MODIFIED to reflect Scheme A
# =============================================================================
def main():
    args = get_arguments()
    config_path_input = args.config # This can be a file or a directory

    print(f"Loading CLIP backbone: {args.backbone}")
    try:
        if args.backbone in ['RN50', 'ViT-B/16']:
            clip_model, preprocess = clip.load(args.backbone)
        else:
             raise ValueError(f"Backbone {args.backbone} loading not fully implemented.")
        clip_model.eval()
        print("CLIP model loaded successfully.")
    except Exception as e:
        print(f"Error loading CLIP model {args.backbone}: {e}")
        return
    
    
    target_datasets_names = args.datasets.split('/')
    print(f"Targeting {len(target_datasets_names)} datasets for processing: {target_datasets_names}")
    if len(target_datasets_names) > 3:
        dataset_group_tag = f"{target_datasets_names[0]}_to_{target_datasets_names[-1]}"
    else:
        dataset_group_tag = "_".join(target_datasets_names)
    dataset_group_tag = dataset_group_tag.replace('/', '_')


    
    base_cfg_for_runs = None
    datasets_info_list = []
    all_results_individual_runs = []
    all_results_standard_eval = []

    if os.path.isfile(config_path_input):
        print(f"\nLoading base configuration from specific file: '{config_path_input}'")
        try:
            with open(config_path_input, 'r') as f:
                base_cfg_for_runs = yaml.safe_load(f)
            print(yaml.dump(deepcopy(base_cfg_for_runs), default_flow_style=False))
        except Exception as e:
            print(f"Error loading base configuration file '{config_path_input}': {e}. Exiting.")
            return
    elif os.path.isdir(config_path_input):
        print(f"\nConfiguration path '{config_path_input}' is a directory. Dataset-specific configs will be loaded if found.")
        default_config_in_dir = os.path.join(config_path_input, "default.yaml")
        if os.path.exists(default_config_in_dir):
            print(f"Loading default config from directory: '{default_config_in_dir}'")
            try:
                with open(default_config_in_dir, 'r') as f:
                    base_cfg_for_runs = yaml.safe_load(f)
                print(yaml.dump(deepcopy(base_cfg_for_runs), default_flow_style=False))
            except Exception as e:
                print(f"Error loading default config '{default_config_in_dir}': {e}. Using empty base config.")
                base_cfg_for_runs = {} # Fallback to empty or handle error
        else:
            base_cfg_for_runs = {} # No specific base file, no default.yaml, use empty dict
            print("No single base config file provided, and no default.yaml in directory. Will rely on dataset-specific configs or an empty base.")

    else: # Path is neither file nor directory
        print(f"Error: Configuration path '{config_path_input}' is not a valid file or directory. Exiting.")
        return




    # --- Pre-loading data for all target datasets ---
    print(f"\n===== Pre-loading data for {len(target_datasets_names)} dataset(s) =====")
    for dataset_name in target_datasets_names:
        print(f"--- Preparing data for: {dataset_name} ---")
        random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
        
        current_dataset_cfg = {} # For this specific dataset
        if os.path.isdir(config_path_input): # If --config was a directory
            try:
                # get_config_file will try to find a config for dataset_name in config_path_input
                current_dataset_cfg = get_config_file(config_path_input, dataset_name)
                print(f"Loaded config for {dataset_name} from directory {config_path_input}:")
                # print(yaml.dump(deepcopy(current_dataset_cfg), default_flow_style=False)) # Can be verbose
            except FileNotFoundError:
                print(f"Warning: No specific config found for {dataset_name} in {config_path_input}. Will use base/default config if available.")
                current_dataset_cfg = deepcopy(base_cfg_for_runs) if base_cfg_for_runs else {}
            except Exception as e:
                print(f"Error loading config for {dataset_name} from {config_path_input}: {e}. Using base/default.")
                current_dataset_cfg = deepcopy(base_cfg_for_runs) if base_cfg_for_runs else {}
        else: # If --config was a single file, current_dataset_cfg is that base config
            current_dataset_cfg = deepcopy(base_cfg_for_runs) if base_cfg_for_runs else {}


        try:
            test_loader, dataset_obj = build_test_data_loader(dataset_name, args.data_root, preprocess)
            template = getattr(dataset_obj, 'template', ["a photo of a {}."])
            cupl_path = getattr(dataset_obj, 'cupl_path', None)

            # Determine known_classnames and known_indices (same logic as before)
            if hasattr(dataset_obj, 'known_classnames_host'):
                known_classnames = dataset_obj.known_classnames_host
            elif hasattr(dataset_obj, 'known_classnames'):
                known_classnames = dataset_obj.known_classnames
            else:
                default_cifar_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
                print(f"Warning: 'known_classnames' not explicitly defined for {dataset_name}. Using {len(default_cifar_classes)}-class defaults (e.g., CIFAR-10).")
                known_classnames = default_cifar_classes # Fallback

            if hasattr(dataset_obj, 'known_class_indices_host'):
                 known_indices = set(dataset_obj.known_class_indices_host)
            elif hasattr(dataset_obj, 'known_class_indices'):
                 known_indices = set(dataset_obj.known_class_indices)
            else:
                 print(f"Warning: 'known_class_indices' not explicitly defined for {dataset_name}. Assuming indices 0 to {len(known_classnames)-1} are known.")
                 known_indices = set(range(len(known_classnames)))


            clip_weights = clip_classifier(known_classnames, template, cupl_path, clip_model, args.coop, args.backbone)

            datasets_info_list.append({
                'name': dataset_name,
                'loader': test_loader,
                'clip_model': clip_model, # clip_model is shared
                'clip_weights': clip_weights,
                'known_indices': known_indices,
                'config': current_dataset_cfg # Store the specific config for this dataset
            })
            print(f"Successfully prepared {dataset_name}. Num samples: {len(test_loader.dataset)}, Num known classes: {len(known_classnames)}")
        except Exception as e:
            print(f"Error preparing data for {dataset_name}: {e}. Skipping this dataset.")
            continue # Skip to the next dataset_name in the loop

    
    print(f"===== Successfully pre-loaded {len(datasets_info_list)} dataset(s) for processing =====\n")

    all_results_standard_eval = [] # Ensure it's initialized here if not globally

    for data_info in datasets_info_list:
        dataset_name = data_info['name']
        loader = data_info['loader']
        clip_weights_val = data_info['clip_weights'] # Use a different variable name like clip_weights_val to avoid conflict if clip_weights is used elsewhere
        known_indices_val = data_info['known_indices'] # Same for known_indices
        current_cfg_for_dataset_val = data_info['config']

        print(f"\n===== Running Standard Evaluation for Dataset: {dataset_name} =====")

        try:
            results_tuple = run_protodcs(current_cfg_for_dataset_val, loader, clip_model, clip_weights_val, dataset_name, known_indices_val)
            all_results_standard_eval.append(results_tuple) # Store full results tuple

        except Exception as e:
            print(f"Error during standard evaluation for {dataset_name}: {e}")
            all_results_standard_eval.append((0,0,0,0,0,0, {}))
            
    if (args.optuna_mode == 0 and all_results_individual_runs) or \
        (args.optuna_mode is None and all_results_standard_eval):
        
        # Determine which results to average
        results_to_average = []
        if args.optuna_mode == 0 and all_results_individual_runs:
            results_to_average = all_results_individual_runs
            avg_acc_s = np.mean([r[0] for r in results_to_average if r]) 
            avg_fpr_s = np.mean([r[1] for r in results_to_average if r])
            avg_fnr_s = np.mean([r[2] for r in results_to_average if r])
            avg_auroc_s = np.mean([r[3] for r in results_to_average if r])
            avg_fpr95_s = np.mean([r[4] for r in results_to_average if r])
            avg_oscr_s = np.mean([r[5] for r in results_to_average if r])
            csID = np.mean([r[6] for r in results_to_average if r])
            avg_ece = np.mean([r[8] for r in results_to_average if r])
            print(f"\n--- Average Results for Optuna Mode 0 (Individual Runs for {dataset_group_tag}) ---")
            print(f"Avg OverallAcc: {avg_acc_s:.2f}%, Avg csIDAcc: {csID:.2f}%, Avg FPR: {avg_fpr_s:.4f}, Avg FNR: {avg_fnr_s:.4f}")
            print(f"Avg AUROC: {avg_auroc_s:.4f}, Avg FPR@95TPR: {avg_fpr95_s:.4f}, Avg OSCR: {avg_oscr_s:.4f}")
            print(f"Avg ECE: {avg_ece:.4f}")


        elif args.optuna_mode is None and all_results_standard_eval:
            results_to_average = all_results_standard_eval
            avg_acc_std = np.mean([r[0] for r in results_to_average if r])
            avg_fpr_std = np.mean([r[1] for r in results_to_average if r])
            avg_fnr_std = np.mean([r[2] for r in results_to_average if r])
            avg_auroc_std = np.mean([r[3] for r in results_to_average if r])
            avg_fpr95_std = np.mean([r[4] for r in results_to_average if r])
            avg_oscr_std = np.mean([r[5] for r in results_to_average if r])
            csID = np.mean([r[6] for r in results_to_average if r])
            avg_ece = np.mean([r[8] for r in results_to_average if r])
            print(f"\n--- Average Results for Standard Evaluation (across {dataset_group_tag}) ---")
            print(f"Avg OverallAcc: {avg_acc_std:.2f}%, Avg csIDAcc: {csID:.2f}%, Avg FPR: {avg_fpr_std:.4f}, Avg FNR: {avg_fnr_std:.4f}")
            print(f"Avg AUROC: {avg_auroc_std:.4f}, Avg FPR@95TPR: {avg_fpr95_std:.4f}, Avg OSCR: {avg_oscr_std:.4f}")
            print(f"Avg ECE: {avg_ece:.4f}")

    print(f"\n===== All processing in main script finished for dataset group '{dataset_group_tag}'. =====")

if __name__ == "__main__":
    main()