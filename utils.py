import os
import yaml
import torch
import math
import numpy as np
import matplotlib.pyplot as plt
import clip # OpenAI CLIP
import json
import torch.nn as nn
import torch.nn.functional as F # Added for cosine similarity
from tqdm import tqdm
from datasets.imagenet import ImageNet
from datasets import build_dataset
from datasets.utils import build_data_loader, AugMixAugmenter
from sklearn import metrics

import torchvision.transforms as transforms
from PIL import Image

# Handle potential OpenCLIP import
# try:
#     import open_clip
# except ImportError:
#     print("Warning: open_clip not installed.")

# Handle torchvision InterpolationMode naming difference
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

# =============================================================================
# Helper Classes and Functions (Implementations from previous answers)
# =============================================================================

class TextEncoderWithPrompt(nn.Module):
    """ Encodes prompts with learned context vectors (for CoOp). """
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        # Extract features at the End-of-Text token position
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

def get_entropy(loss, clip_weights):
    max_entropy = math.log2(clip_weights.size(1))
    return float(loss / max_entropy)

def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

def come_entropy(logits):
    """ Calculates COME entropy (normalized). """
    if not isinstance(logits, torch.Tensor) or logits.numel() == 0:
        return torch.tensor(0.0, device=logits.device if isinstance(logits, torch.Tensor) else 'cpu')
    # Calculate Dirichlet strength alpha
    alpha = torch.exp(logits)
    S = alpha.sum(dim=-1, keepdim=True)
    S = torch.clamp(S, min=1e-9) # Prevent division by zero
    K = logits.size(-1)
    if K == 0: return torch.tensor(0.0, device=logits.device)

    belief = (alpha - 1) / S
    uncertainty = K / S
    # Clamp opinion components before log to avoid nan/inf
    opinion = torch.cat([torch.clamp(belief, min=1e-10), torch.clamp(uncertainty, min=1e-10)], dim=-1)

    # Calculate entropy: -sum(opinion * log(opinion))
    entropy = -torch.sum(opinion * torch.log(opinion), dim=-1)

    # Calculate max entropy: log(K + 1)
    max_entropy_val = K + 1
    if max_entropy_val <= 1: max_entropy = torch.tensor(0.0, device=logits.device)
    else: max_entropy = torch.log(torch.tensor(max_entropy_val, dtype=torch.float, device=logits.device))

    # Normalize entropy (handle potential zero max_entropy)
    if max_entropy <= 1e-9: return entropy.mean()
    return entropy.mean() / max_entropy

def avg_entropy(outputs):
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True)
    avg_logits = logits.logsumexp(dim=0) - np.log(logits.shape[0])
    min_real = torch.finfo(avg_logits.dtype).min
    avg_logits = torch.clamp(avg_logits, min=min_real)
    return -(avg_logits * torch.exp(avg_logits)).sum(dim=-1)

def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = float(correct[: topk].reshape(-1).float().sum(0, keepdim=True).cpu().numpy())
    acc = 100 * acc / target.shape[0]
    return acc

def clip_classifier(classnames, template, cupl_path, clip_model, coop=False, backbone='RN50'):
    """ Generates text embeddings for classification using CLIP. """
    # --- Tokenizer Setup ---
    tokenizer = None
    if backbone == 'OpenCLIP':
        try: import open_clip; tokenizer = open_clip.get_tokenizer('hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K') # Example
        except ImportError: raise ImportError("open_clip required for OpenCLIP backbone.")
    # --- CoOp Setup ---
    ctx = None
    if coop:
        n_ctx = 4
        coop_paths = {
            'RN50': '/path/to/your/coop_rn50_weights.pth.tar',
            'ViT-B/16': '/path/to/your/coop_vitb16_weights.pth.tar'
        }
        if backbone not in coop_paths: raise ValueError(f"CoOp path not defined for backbone: {backbone}")
        coop_path_actual = coop_paths[backbone]
        if not os.path.exists(coop_path_actual): raise FileNotFoundError(f"CoOp weights not found: {coop_path_actual}")
        try:
            # Adjust key access based on your checkpoint structure
            state_dict = torch.load(coop_path_actual, map_location='cpu')['state_dict']
            ctx = state_dict['ctx'].unsqueeze(0).cuda().type(clip_model.dtype)
        except KeyError: raise KeyError(f"Could not find 'state_dict' or 'ctx' in {coop_path_actual}")
    # --- CUPL Setup ---
    cupl_prompts = {}
    if cupl_path and os.path.exists(cupl_path):
        try:
            with open(cupl_path, 'r') as f: cupl_prompts = json.load(f)
        except Exception as e: print(f"Warning: CUPL load error {cupl_path}: {e}")
    elif cupl_path: print(f"Warning: CUPL path not found: {cupl_path}")
    # --- Generate Embeddings ---
    with torch.no_grad():
        clip_weights_list = []
        print(f"Generating text features for {len(classnames)} classes...")
        for classname in tqdm(classnames, desc="Encoding text"): # Add progress bar
            classname_processed = classname.replace('_', ' ')
            texts_for_class = [t.format(classname_processed) for t in template]
            if classname in cupl_prompts: texts_for_class += cupl_prompts[classname]

            if coop and ctx is not None: # CoOp encoding
                prompts_coop = [f'a photo of a {classname_processed}.'] # Simple base prompt for CoOp
                tokenized_prompts = clip.tokenize(prompts_coop).cuda()
                embedding = clip_model.token_embedding(tokenized_prompts).type(clip_model.dtype)
                prefix = embedding[:, :1, :]; suffix = embedding[:, 1 + n_ctx :, :]
                prompts_engineered = torch.cat([prefix, ctx.type(clip_model.dtype), suffix], dim=1) # Ensure ctx dtype matches
                text_encoder_w_prompt = TextEncoderWithPrompt(clip_model)
                class_embedding = text_encoder_w_prompt(prompts_engineered, tokenized_prompts)
                class_embedding = class_embedding.squeeze(0)
            else: # Standard encoding
                if backbone == 'OpenCLIP' and tokenizer:
                    tokens = tokenizer(texts_for_class).cuda()
                else: # Use OpenAI CLIP tokenizer
                    tokens = clip.tokenize(texts_for_class).cuda()
                class_embeddings = clip_model.encode_text(tokens)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)

            class_embedding = class_embedding / class_embedding.norm() # Final normalization
            clip_weights_list.append(class_embedding)
        # Stack into final weight matrix
        clip_weights = torch.stack(clip_weights_list, dim=1).cuda() # Shape: [FeatureDim, NumClasses]
        clip_weights = clip_weights / torch.clamp(clip_weights.norm(dim=0, keepdim=True), min=1e-8)
    print("Text features generated.")
    return clip_weights

def get_clip_logits(images, clip_model, clip_weights):
    if isinstance(images, list):
        images = torch.cat(images, dim=0).cuda()
    elif isinstance(images, torch.Tensor):
        images = images.cuda()
    if images.ndim == 3:
        images = images.unsqueeze(0)
    elif images.ndim != 4:
        raise ValueError(f"Unexpected image tensor shape: {images.shape}")
    
    with torch.no_grad():
        image_features = clip_model.encode_image(images)
        image_features = image_features / torch.clamp(image_features.norm(dim=-1, keepdim=True), min=1e-8)
        clip_logits = 100. * image_features.float() @ clip_weights.float()
    
    if image_features.size(0) == 1:
        final_image_features = image_features
        final_clip_logits = clip_logits
        _, pred_idx = final_clip_logits.topk(1, 1, True, True)
        pred_index = int(pred_idx.item())
    else:
        batch_entropy = softmax_entropy(clip_logits)
        num_select = max(1, int(batch_entropy.size(0) * 0.1))
        selected_idx = torch.argsort(batch_entropy, descending=False)[:num_select]
        final_image_features = image_features[selected_idx].mean(0, keepdim=True)
        final_clip_logits = clip_logits[selected_idx].mean(0, keepdim=True)
        _, pred_idx = final_clip_logits.topk(1, 1, True, True)
        pred_index = int(pred_idx.item())
    # caclulate OS score
    final_feature_for_sim = final_image_features.squeeze(0)
    final_cos_sim_text = F.cosine_similarity(final_feature_for_sim.unsqueeze(0), clip_weights.T, dim=1)
    final_max_cos_sim_text, _ = final_cos_sim_text.max(dim=0)
    final_max_cos_sim_text = torch.clamp(final_max_cos_sim_text, 0.0, 1.0)  # limit cosine similarity to [0, 1]
    os_score_final = 1.0 - final_max_cos_sim_text
    if os_score_final < 0:
        print(f"Warning: Negative os_score_final detected ({os_score_final.item()}). Clamping to 0.")
        os_score_final = torch.tensor(0.0, device=os_score_final.device)
    
    return final_image_features, final_clip_logits, pred_index, os_score_final.item()

def get_preprocess():
    normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                std=[0.26862954, 0.26130258, 0.27577711])
    # normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5],
    #                             std=[0.5, 0.5, 0.5]) # For OpenCLIP
    base_transform = transforms.Compose([
        transforms.Resize(224, interpolation=BICUBIC),
        transforms.CenterCrop(224)])
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        normalize])
    aug_preprocess = AugMixAugmenter(base_transform, preprocess, n_views=63, augmix=True)

    return aug_preprocess

def get_config_file(config_path, dataset_name):
    if os.path.isfile(config_path):
        print(f"Loading configuration directly from file: {config_path}")
        config_file = config_path
    elif os.path.isdir(config_path):
        if dataset_name.startswith("tiny") and dataset_name[4:].isdigit():
            config_name = "ood-tiny.yaml"
        elif dataset_name.startswith("ood") and dataset_name[3:].isdigit():
            config_name = "ood-cifar10.yaml"
        elif dataset_name.startswith("ood100c") and dataset_name[7:].isdigit():
            config_name = "ood-cifar100.yaml"
        elif dataset_name == "I": config_name = "imagenet.yaml"
        elif dataset_name in ["A", "V", "R", "S"]: config_name = f"imagenet_{dataset_name.lower()}.yaml"
        else: config_name = f"{dataset_name}.yaml"
        config_file = os.path.join(config_path, config_name)
    else:
        raise FileNotFoundError(f"Configuration path is not a valid file or directory: {config_path}")
    
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    
    with open(config_file, 'r') as file:
        cfg = yaml.safe_load(file)
    return cfg

def build_test_data_loader(dataset_name, root_path, preprocess):
    if dataset_name == 'I':
        preprocess = get_preprocess()
        dataset = ImageNet(root_path, preprocess)
        test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=1, num_workers=8, shuffle=True)

    elif dataset_name in ['A', 'V', 'R', 'S']:
        preprocess = get_preprocess()
        dataset = build_dataset(f"imagenet-{dataset_name.lower()}", root_path)
        test_loader = build_data_loader(
            data_source=dataset.test, batch_size=1, is_train=False,
            tfm=preprocess, shuffle=True # Using passed-in preprocess
        )
    elif dataset_name.startswith("ood100c") and dataset_name[7:].isdigit():
        dataset = build_dataset(dataset_name, root_path)
        test_loader = build_data_loader(
            data_source=dataset.test, batch_size=1, is_train=False,
            tfm=preprocess, shuffle=True
        )
    elif dataset_name.startswith("tiny") and dataset_name[4:].isdigit():
        dataset = build_dataset(dataset_name, root_path)
        test_loader = build_data_loader(
            data_source=dataset.test, batch_size=1, is_train=False,
            tfm=preprocess, shuffle=True
        )
    else:
        preprocess = get_preprocess()
        dataset = build_dataset(dataset_name, root_path)
        test_loader = build_data_loader(
            data_source=dataset.test, batch_size=1, is_train=False,
            tfm=preprocess, shuffle=True
        )

    return test_loader, dataset

# =============================================================================
# Plotting Function (Modified for SW-GMM-os)
# =============================================================================

def find_optimal_threshold(id_scores, ood_scores):
    """ Finds threshold minimizing combined misclassification rate based on scores. """
    id_scores_finite = id_scores[np.isfinite(id_scores)]; ood_scores_finite = ood_scores[np.isfinite(ood_scores)]
    if id_scores_finite.size == 0 and ood_scores_finite.size == 0: return None
    if id_scores_finite.size == 0: return np.min(ood_scores_finite) - 1e-6 if ood_scores_finite.size > 0 else 0.5
    if ood_scores_finite.size == 0: return np.max(id_scores_finite) + 1e-6 if id_scores_finite.size > 0 else 0.5
    all_scores = np.unique(np.concatenate((id_scores_finite, ood_scores_finite))); min_error_rate = float('inf'); optimal_threshold = None
    # Avoid name collision with threshold() method if matplotlib is imported differently
    for threshold_val in all_scores:
        fpr = np.sum(id_scores_finite >= threshold_val) / len(id_scores_finite)
        fnr = np.sum(ood_scores_finite < threshold_val) / len(ood_scores_finite)
        current_error_rate = fpr + fnr
        # Use <= to prefer higher threshold in case of tie, potentially slightly better for OOD recall
        if current_error_rate <= min_error_rate:
            min_error_rate = current_error_rate
            optimal_threshold = threshold_val
    # Handle cases where optimal_threshold might not be set (e.g., perfect separation at multiple points)
    if optimal_threshold is None and all_scores.size > 0 :
        optimal_threshold = np.median(all_scores) # Fallback to median if needed
    elif optimal_threshold is None:
        optimal_threshold = 0.5 # Default fallback
    return optimal_threshold


# MODIFIED log_and_plot_ood_metrics function
def log_and_plot_ood_metrics(
    uncertainties_data=None,
    os_scores_initial_data=None,
    os_scores_final_data=None,
    is_known_labels_data=None,
    dynamic_thresholds_C_data=None,
    dynamic_thresholds_A_data=None, # NEW: For plotting dynamic A
    dynamic_thresholds_B_data=None, # NEW: For plotting dynamic B
    data_path=None,
    filename_prefix="ood_metrics_dynAB", # Reflect dynamic A&B
    percentile_for_A_suggestion=10 # For static suggestion based on overall data
):
    # ... (data loading logic remains similar, ensure to load 'thresholds_used_A' and 'thresholds_used_B' if from file) ...
    print("\n--- Generating Plots for Dynamic A & B Scheme ---")
    # --- Data Loading and Validation ---
    loaded_from_file = False
    if data_path and os.path.exists(data_path):
        try:
            data = np.load(data_path, allow_pickle=True)
            uncertainties_data = data.get('uncertainties')
            os_scores_initial_data = data.get('os_scores_initial')
            os_scores_final_data = data.get('os_scores_final')
            is_known_labels_data = data.get('is_known')
            dynamic_thresholds_C_data = data.get('thresholds_used_C')
            dynamic_thresholds_A_data = data.get('thresholds_used_A') # Load dynamic A
            dynamic_thresholds_B_data = data.get('thresholds_used_B') # Load dynamic B
            print(f"Loaded OOD metrics data from {data_path}")
            loaded_from_file = True
        except Exception as e: # Catch more specific errors if possible
            print(f"Error loading data from {data_path}: {e}.")
            # Ensure all *required* data for basic plots is present
            if any(d is None for d in [uncertainties_data, os_scores_final_data, is_known_labels_data, dynamic_thresholds_C_data]):
                print("Error: Missing essential data for plotting even after trying to load from file.")
                return
    elif any(d is None for d in [uncertainties_data, os_scores_final_data, is_known_labels_data, dynamic_thresholds_C_data]):
        print("Error: Missing essential data lists for plotting.")
        return

    # Convert to numpy arrays
    uncertainties = np.asarray(uncertainties_data)
    os_scores_initial = np.asarray(os_scores_initial_data) if os_scores_initial_data is not None else np.array([])
    os_scores_final = np.asarray(os_scores_final_data)
    is_known_labels = np.asarray(is_known_labels_data)
    thresholds_C_used = np.asarray(dynamic_thresholds_C_data)
    thresholds_A_used = np.asarray(dynamic_thresholds_A_data) if dynamic_thresholds_A_data is not None else np.array([])
    thresholds_B_used = np.asarray(dynamic_thresholds_B_data) if dynamic_thresholds_B_data is not None else np.array([])


    # ... (ID/OOD indices, fig_dir setup remain similar) ...
    id_indices = np.where(is_known_labels == True)[0]
    ood_indices = np.where(is_known_labels == False)[0]
    fig_dir = 'fig_dynAB' # reflect dynamic A&B
    os.makedirs(fig_dir, exist_ok=True)


    # --- Calculate Suggested Static Thresholds A and B (based on overall initial data) ---
    # This is for reference/comparison with the dynamic ones.
    static_suggested_A = None
    static_suggested_B = None
    optimal_thresh_final_static = None # Static optimal for final scores

    id_os_initial_finite = os_scores_initial[id_indices][np.isfinite(os_scores_initial[id_indices])]
    ood_os_initial_finite = os_scores_initial[ood_indices][np.isfinite(os_scores_initial[ood_indices])]
    id_os_final_finite = os_scores_final[id_indices][np.isfinite(os_scores_final[id_indices])]
    ood_os_final_finite = os_scores_final[ood_indices][np.isfinite(os_scores_final[ood_indices])]

    if id_os_initial_finite.size > 10:
        try:
            static_suggested_A = np.percentile(id_os_initial_finite, percentile_for_A_suggestion)
            print(f"Static Suggested Th. A (overall {percentile_for_A_suggestion}th %ile init ID OS): {static_suggested_A:.4f}")
        except Exception: static_suggested_A = None
    if id_os_initial_finite.size > 0 and ood_os_initial_finite.size > 0:
        try:
            static_suggested_B = find_optimal_threshold(id_os_initial_finite, ood_os_initial_finite)
            if static_suggested_B is not None:
                print(f"Static Suggested Th. B (overall optimal sep. init OS): {static_suggested_B:.4f}")
        except Exception: static_suggested_B = None
    if id_os_final_finite.size > 0 and ood_os_final_finite.size > 0:
        try:
            optimal_thresh_final_static = find_optimal_threshold(id_os_final_finite, ood_os_final_finite)
            if optimal_thresh_final_static is not None:
                print(f"Optimal Static Th. (overall final OS, ref for C): {optimal_thresh_final_static:.4f}")
        except Exception: optimal_thresh_final_static = None


    # # --- Plot 1: Uncertainty (No change) ---
    # # ... (same as before) ...
    # save_path_unc = os.path.join(fig_dir, f'{filename_prefix}_uncertainty_dist.png')
    # plt.figure(figsize=(10, 6)); plot_title_unc = f'Final Uncertainty Scores ({filename_prefix})'; unc_plotted = False
    # if uncertainties.size > 0:
    #     all_unc_finite = uncertainties[np.isfinite(uncertainties)]
    #     if all_unc_finite.size > 0:
    #         min_u, max_u = np.min(all_unc_finite), np.max(all_unc_finite); range_u = max_u - min_u; pad_u = range_u*0.05 if range_u > 1e-9 else 0.05
    #         xlim_u = (min_u - pad_u, max_u + pad_u); bins_u = np.linspace(xlim_u[0], xlim_u[1], 50)
    #         id_unc_finite_plot = uncertainties[id_indices][np.isfinite(uncertainties[id_indices])]
    #         ood_unc_finite_plot = uncertainties[ood_indices][np.isfinite(uncertainties[ood_indices])]
    #         if id_unc_finite_plot.size > 0: plt.hist(id_unc_finite_plot, bins=bins_u, density=True, alpha=0.7, color='royalblue', label=f'ID ({len(id_unc_finite_plot)})'); unc_plotted=True
    #         if ood_unc_finite_plot.size > 0: plt.hist(ood_unc_finite_plot, bins=bins_u, density=True, alpha=0.7, color='darkorange', label=f'OOD ({len(ood_unc_finite_plot)})'); unc_plotted=True
    #         plt.xlim(xlim_u)
    #     else: plot_title_unc += " (No Finite Data)"
    # else: plot_title_unc += " (No Data)"
    # plt.xlabel('Uncertainty Score (Final)'); plt.ylabel('Density'); plt.title(plot_title_unc)
    # if unc_plotted: plt.legend()
    # plt.grid(True, alpha=0.5); plt.tight_layout(); plt.savefig(save_path_unc, dpi=300); plt.close(); print(f"Saved final uncertainty plot to {save_path_unc}")


    # --- Plot 2: Initial OS Score Distribution with Static Suggested A & B ---
    # ... (same as before, but using static_suggested_A and static_suggested_B for the lines) ...
    if os_scores_initial.size > 0:
        save_path_os_initial = os.path.join(fig_dir, f'{filename_prefix}_initial_os_score_dist_static_AB.png')
        plt.figure(figsize=(10, 6)); plot_title_os_initial = f'Initial OS Score Distribution ({filename_prefix}) - Static Suggested A & B'; os_initial_plotted = False
        all_os_initial_finite_plot = os_scores_initial[np.isfinite(os_scores_initial)]
        if all_os_initial_finite_plot.size > 0:
            min_os_i, max_os_i = np.min(all_os_initial_finite_plot), np.max(all_os_initial_finite_plot); range_os_i = max_os_i - min_os_i; pad_os_i = range_os_i * 0.05 if range_os_i > 1e-9 else 0.05
            xlim_os_i = (min_os_i - pad_os_i, max_os_i + pad_os_i); bins_os_i = np.linspace(xlim_os_i[0], xlim_os_i[1], 50)
            if id_os_initial_finite.size > 0: plt.hist(id_os_initial_finite, bins=bins_os_i, density=True, alpha=0.7, color='royalblue', label=f'ID ({len(id_os_initial_finite)})'); os_initial_plotted=True
            if ood_os_initial_finite.size > 0: plt.hist(ood_os_initial_finite, bins=bins_os_i, density=True, alpha=0.7, color='darkorange', label=f'OOD ({len(ood_os_initial_finite)})'); os_initial_plotted=True
            if static_suggested_A is not None: plt.axvline(static_suggested_A, color='red', linestyle=':', linewidth=2.0, label=f'Static Suggested A ({percentile_for_A_suggestion}th %ile) ({static_suggested_A:.3f})')
            if static_suggested_B is not None: plt.axvline(static_suggested_B, color='green', linestyle='--', linewidth=2.5, label=f'Static Suggested B (Optimal Sep.) ({static_suggested_B:.3f})')
            plt.xlim(xlim_os_i)
        else: plot_title_os_initial += " (No Finite Initial OS Data)"
        plt.xlabel('Initial Openness Score'); plt.ylabel('Density'); plt.title(plot_title_os_initial)
        # if os_initial_plotted or static_suggested_A is not None or static_suggested_B is not None: plt.legend()
        plt.grid(True, alpha=0.5); plt.tight_layout(); plt.savefig(save_path_os_initial, dpi=300); plt.close(); print(f"Saved initial OS score plot to {save_path_os_initial}")


    # --- Plot 3: Final OS Score Distribution (No change) ---
    # ... (same as before, using optimal_thresh_final_static) ...
    save_path_os_final = os.path.join(fig_dir, f'{filename_prefix}_final_os_score_dist_optimal_refC.png')
    plt.figure(figsize=(10, 6)); plot_title_os_final = f'Final OS Score Distribution ({filename_prefix}) - Ref for C'; os_final_plotted = False
    if os_scores_final.size > 0 :
        all_os_final_finite_plot = os_scores_final[np.isfinite(os_scores_final)]
        if all_os_final_finite_plot.size > 0:
            min_os_f, max_os_f = np.min(all_os_final_finite_plot), np.max(all_os_final_finite_plot); range_os_f = max_os_f - min_os_f; pad_os_f = range_os_f * 0.05 if range_os_f > 1e-9 else 0.05
            xlim_os_f = (min_os_f - pad_os_f, max_os_f + pad_os_f); bins_os_f = np.linspace(xlim_os_f[0], xlim_os_f[1], 50)
            if id_os_final_finite.size > 0: plt.hist(id_os_final_finite, bins=bins_os_f, density=True, alpha=0.7, color='royalblue', label=f'ID ({len(id_os_final_finite)})'); os_final_plotted=True
            if ood_os_final_finite.size > 0: plt.hist(ood_os_final_finite, bins=bins_os_f, density=True, alpha=0.7, color='darkorange', label=f'OOD ({len(ood_os_final_finite)})'); os_final_plotted=True
            if optimal_thresh_final_static is not None: plt.axvline(optimal_thresh_final_static, color='black', linestyle='--', linewidth=2.5, label=f'Optimal Static Th. (Ref. C) ({optimal_thresh_final_static:.3f})')
            plt.xlim(xlim_os_f)
        else: plot_title_os_final += " (No Finite Final OS Data)"
    else: plot_title_os_final += " (No Final OS Data)"
    plt.xlabel('Final Openness Score'); plt.ylabel('Density'); plt.title(plot_title_os_final)
    if os_final_plotted or optimal_thresh_final_static is not None: plt.legend()
    plt.grid(True, alpha=0.5); plt.tight_layout(); plt.savefig(save_path_os_final, dpi=300); plt.close(); print(f"Saved final OS score plot to {save_path_os_final}")


    # # --- Plot 4, 5, 6: Dynamic Threshold Trajectories A, B, C ---
    # steps = np.arange(len(thresholds_C_used)) # Assuming all dynamic threshold arrays have same length as C

    # # Plot Dynamic A Trajectory
    # if thresholds_A_used.size > 0:
    #     save_path_thresh_A = os.path.join(fig_dir, f'{filename_prefix}_dynamic_threshold_A_trajectory.png')
    #     plt.figure(figsize=(10, 5)); plt.title(f'Dynamic Threshold A Trajectory ({filename_prefix})')
    #     plt.plot(steps, thresholds_A_used, color='blue', linestyle='-', linewidth=2, label='Dynamic Threshold A')
    #     if static_suggested_A is not None: plt.axhline(static_suggested_A, color='grey', linestyle=':', linewidth=1.5, label=f'Static Suggested A ({static_suggested_A:.3f})')
    #     plt.xlabel('Test Sample Index'); plt.ylabel('OS Threshold A Value'); plt.legend(); plt.grid(True, alpha=0.5)
    #     min_tA, max_tA = np.min(thresholds_A_used[np.isfinite(thresholds_A_used)]), np.max(thresholds_A_used[np.isfinite(thresholds_A_used)])
    #     if np.isfinite(min_tA) and np.isfinite(max_tA):
    #         range_tA = max_tA - min_tA; pad_tA = range_tA*0.05 if range_tA > 1e-9 else 0.05
    #         plt.ylim(max(min_tA - pad_tA, -0.05), min(max_tA + pad_tA, 1.05)); # Adjusted y-limits
    #     plt.tight_layout(); plt.savefig(save_path_thresh_A, dpi=300); plt.close(); print(f"Saved dynamic threshold A plot to {save_path_thresh_A}")

    # # Plot Dynamic B Trajectory
    # if thresholds_B_used.size > 0:
    #     save_path_thresh_B = os.path.join(fig_dir, f'{filename_prefix}_dynamic_threshold_B_trajectory.png')
    #     plt.figure(figsize=(10, 5)); plt.title(f'Dynamic Threshold B Trajectory ({filename_prefix})')
    #     plt.plot(steps, thresholds_B_used, color='green', linestyle='-', linewidth=2, label='Dynamic Threshold B')
    #     if static_suggested_B is not None: plt.axhline(static_suggested_B, color='grey', linestyle=':', linewidth=1.5, label=f'Static Suggested B ({static_suggested_B:.3f})')
    #     plt.xlabel('Test Sample Index'); plt.ylabel('OS Threshold B Value'); plt.legend(); plt.grid(True, alpha=0.5)
    #     min_tB, max_tB = np.min(thresholds_B_used[np.isfinite(thresholds_B_used)]), np.max(thresholds_B_used[np.isfinite(thresholds_B_used)])
    #     if np.isfinite(min_tB) and np.isfinite(max_tB):
    #         range_tB = max_tB - min_tB; pad_tB = range_tB*0.05 if range_tB > 1e-9 else 0.05
    #         plt.ylim(max(min_tB - pad_tB, -0.05), min(max_tB + pad_tB, 1.05)); # Adjusted y-limits
    #     plt.tight_layout(); plt.savefig(save_path_thresh_B, dpi=300); plt.close(); print(f"Saved dynamic threshold B plot to {save_path_thresh_B}")

    # # Plot Dynamic C Trajectory (No change from previous, but ensure optimal_thresh_final_static is used for horizontal line)
    # if thresholds_C_used.size > 0:
    #     save_path_thresh_C = os.path.join(fig_dir, f'{filename_prefix}_dynamic_threshold_C_trajectory.png')
    #     plt.figure(figsize=(10, 5)); plt.title(f'Dynamic OS Threshold C Trajectory ({filename_prefix})')
    #     plt.plot(steps, thresholds_C_used, color='red', linestyle='-', linewidth=2, label='Dynamic OS Threshold C (GMM)')
    #     if optimal_thresh_final_static is not None: plt.axhline(optimal_thresh_final_static, color='black', linestyle=':', linewidth=1.5, label=f'Optimal Static Th. (Final OS) ({optimal_thresh_final_static:.3f})')
    #     plt.xlabel('Test Sample Index'); plt.ylabel('OS Threshold C Value'); plt.legend(); plt.grid(True, alpha=0.5)
    #     min_tC, max_tC = np.min(thresholds_C_used[np.isfinite(thresholds_C_used)]), np.max(thresholds_C_used[np.isfinite(thresholds_C_used)])
    #     if np.isfinite(min_tC) and np.isfinite(max_tC):
    #         range_tC = max_tC - min_tC; pad_tC = range_tC*0.05 if range_tC > 1e-9 else 0.05
    #         plt.ylim(max(min_tC - pad_tC, -0.1), min(max_tC + pad_tC, 1.1));
    #     plt.tight_layout(); plt.savefig(save_path_thresh_C, dpi=300); plt.close(); print(f"Saved dynamic threshold C plot to {save_path_thresh_C}")

    # print("--- Plotting and Threshold Suggestion Complete ---")

def plot_os_score_distribution_at_step(
    os_scores_data,         # Numpy array of OS scores at the current step
    is_known_labels_data,   # Numpy array of boolean/int (1 for ID, 0 for OOD)
    output_dir,             # Directory to save the plots
    filename_prefix,        # Prefix for the plot filenames (e.g., "initial_os_step_500")
    plot_title_suffix=""    # Optional suffix for plot titles (e.g., " - Step 500")
):
    """
    Plots the distribution of OS scores for ID and OOD samples at a specific step.
    Generates two plots: one with density and one with counts.
    """
    if not isinstance(os_scores_data, np.ndarray) or not isinstance(is_known_labels_data, np.ndarray):
        print("Warning: plot_os_score_distribution_at_step expects numpy arrays for scores and labels.")
        return
    if os_scores_data.size == 0 or is_known_labels_data.size == 0 or os_scores_data.size != is_known_labels_data.size:
        print(f"Warning: Invalid data for plotting OS score distribution for {filename_prefix}. Sizes: scores {os_scores_data.size}, labels {is_known_labels_data.size}")
        return

    os.makedirs(output_dir, exist_ok=True)

    id_indices = np.where(is_known_labels_data == 1)[0] # Assuming 1 for ID, 0 for OOD
    ood_indices = np.where(is_known_labels_data == 0)[0]

    os_scores_id = os_scores_data[id_indices]
    os_scores_ood = os_scores_data[ood_indices]

    os_scores_id_finite = os_scores_id[np.isfinite(os_scores_id)]
    os_scores_ood_finite = os_scores_ood[np.isfinite(os_scores_ood)]

    all_os_finite = os_scores_data[np.isfinite(os_scores_data)]
    if all_os_finite.size == 0:
        print(f"Warning: No finite OS scores to plot for {filename_prefix}.")
        return

    min_os, max_os = np.min(all_os_finite), np.max(all_os_finite)
    # Handle case where min_os and max_os are the same (e.g., all scores are identical)
    if min_os == max_os:
        # Create a small range around the single value for binning
        range_os = 0.1 if max_os == 0 else abs(max_os * 0.1) # Avoid 0 range
        if range_os == 0: range_os = 0.1 # Absolute fallback
        pad_os = range_os * 0.5
    else:
        range_os = max_os - min_os
        pad_os = range_os * 0.05 if range_os > 1e-9 else 0.05

    xlim_os = (min_os - pad_os, max_os + pad_os)
    bins_os = np.linspace(xlim_os[0], xlim_os[1], 50)

    # Plot 1: Density
    plt.figure(figsize=(10, 6))
    plot_title_density = f'OS Score Distribution (Density){plot_title_suffix}'
    density_plotted = False
    if os_scores_id_finite.size > 0:
        plt.hist(os_scores_id_finite, bins=bins_os, density=True, alpha=0.7, color='royalblue', label=f'ID ({len(os_scores_id_finite)})')
        density_plotted = True
    if os_scores_ood_finite.size > 0:
        plt.hist(os_scores_ood_finite, bins=bins_os, density=True, alpha=0.7, color='darkorange', label=f'OOD ({len(os_scores_ood_finite)})')
        density_plotted = True
    
    plt.xlim(xlim_os)
    plt.xlabel('Openness Score')
    plt.ylabel('Density')
    plt.title(plot_title_density)
    if density_plotted:
        plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    save_path_density = os.path.join(output_dir, f'{filename_prefix}_density.png')
    plt.savefig(save_path_density, dpi=150)
    plt.close()
    # print(f"Saved OS score density plot to {save_path_density}")

    # Plot 2: Counts
    plt.figure(figsize=(10, 6))
    plot_title_counts = f'OS Score Distribution (Counts){plot_title_suffix}'
    counts_plotted = False
    if os_scores_id_finite.size > 0:
        plt.hist(os_scores_id_finite, bins=bins_os, density=False, alpha=0.7, color='royalblue', label=f'ID ({len(os_scores_id_finite)})')
        counts_plotted = True
    if os_scores_ood_finite.size > 0:
        plt.hist(os_scores_ood_finite, bins=bins_os, density=False, alpha=0.7, color='darkorange', label=f'OOD ({len(os_scores_ood_finite)})')
        counts_plotted = True

    plt.xlim(xlim_os)
    plt.xlabel('Openness Score')
    plt.ylabel('Number of Samples')
    plt.title(plot_title_counts)
    if counts_plotted:
        plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    save_path_counts = os.path.join(output_dir, f'{filename_prefix}_counts.png')
    plt.savefig(save_path_counts, dpi=150)
    plt.close()
    # print(f"Saved OS score counts plot to {save_path_counts}")

def save_and_plot_reliability_diagram(preds, confs, labels, save_dir, filename_prefix, n_bins=15):
    """
    Calculates data for, plots, and saves a reliability diagram.

    Args:
        preds, confs, labels (np.array): Prediction data.
        save_dir (str): Directory to save the plot and data.
        filename_prefix (str): Prefix for the output files.
        n_bins (int): Number of bins.
    """
    preds = np.array(preds)
    confs = np.array(confs)
    labels = np.array(labels)
    
    os.makedirs(save_dir, exist_ok=True)
    
    if len(preds) == 0:
        return

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    avg_confs_in_bins = []
    accuracies_in_bins = []
    proportions_in_bins = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confs > bin_lower) & (confs <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        proportions_in_bins.append(prop_in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(labels[in_bin] == preds[in_bin])
            avg_conf_in_bin = np.mean(confs[in_bin])
            avg_confs_in_bins.append(avg_conf_in_bin)
            accuracies_in_bins.append(accuracy_in_bin)
        else:
            avg_confs_in_bins.append(0)
            accuracies_in_bins.append(0)

    # Save raw data for later plotting/comparison
    np.savez(
        os.path.join(save_dir, f"{filename_prefix}_reliability_data.npz"),
        avg_confs=np.array(avg_confs_in_bins),
        accuracies=np.array(accuracies_in_bins),
        proportions=np.array(proportions_in_bins),
        bin_lowers=bin_lowers,
    )

    # Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    
    # Reliability Plot
    ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    bar_width = 1.0 / n_bins
    ax1.bar(bin_lowers, accuracies_in_bins, width=bar_width, edgecolor='black', alpha=0.7, align='edge', label='Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'Reliability Diagram for {filename_prefix}')
    ax1.legend()
    ax1.grid(True, linestyle='--')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Confidence Distribution Plot
    ax2.bar(bin_lowers, proportions_in_bins, width=bar_width, edgecolor='black', alpha=0.7, align='edge')
    ax2.set_xlabel('Confidence')
    ax2.set_ylabel('Proportion of Samples')
    ax2.grid(True, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{filename_prefix}_reliability_diagram.pdf"))
    plt.close()


def save_and_plot_uncertainty_accuracy_curve(uncertainties, preds, labels, save_dir, filename_prefix):
    """
    Calculates data for, plots, and saves an uncertainty-accuracy (rejection) curve.

    Args:
        uncertainties (np.array): Uncertainty score for each sample (higher means more uncertain).
        preds, labels (np.array): Prediction data.
        save_dir (str): Directory to save the plot and data.
        filename_prefix (str): Prefix for the output files.
    """
    uncertainties = np.array(uncertainties)
    preds = np.array(preds)
    labels = np.array(labels)

    os.makedirs(save_dir, exist_ok=True)
    
    if len(preds) == 0:
        return

    # Sort samples by uncertainty (descending)
    sorted_indices = np.argsort(uncertainties)[::-1]
    sorted_correctness = (preds[sorted_indices] == labels[sorted_indices])

    rejection_rates = np.linspace(0, 0.5, 51) # Reject up to 50% of data
    accuracies_on_remaining = []
    
    for rate in rejection_rates:
        n_to_reject = int(len(sorted_correctness) * rate)
        remaining_correctness = sorted_correctness[n_to_reject:]
        if len(remaining_correctness) > 0:
            accuracy = np.mean(remaining_correctness)
            accuracies_on_remaining.append(accuracy)
        else:
            accuracies_on_remaining.append(1.0) # Or np.nan, depending on preference

    # Calculate Area Under the Curve (AUC)
    auc = metrics.auc(rejection_rates, accuracies_on_remaining)

    # Save raw data
    np.savez(
        os.path.join(save_dir, f"{filename_prefix}_uncertainty_accuracy_data.npz"),
        rejection_rates=rejection_rates,
        accuracies=np.array(accuracies_on_remaining),
        auc=auc
    )

    # Plotting
    plt.figure(figsize=(8, 6))
    plt.plot(rejection_rates, accuracies_on_remaining, marker='o', linestyle='-', label=f'ProtoDCS (AUC={auc:.3f})')
    plt.xlabel('Rejection Rate (based on uncertainty)')
    plt.ylabel('Accuracy on Remaining Samples')
    plt.title(f'Uncertainty-Accuracy Curve for {filename_prefix}')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.ylim(bottom=min(accuracies_on_remaining) - 0.05, top=1.02)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{filename_prefix}_uncertainty_accuracy_curve.pdf"))
    plt.close()