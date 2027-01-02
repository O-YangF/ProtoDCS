# ProtoDCS

Official PyTorch implementation of the **IEEE TCSVT 2026** paper:

> **ProtoDCS: Toward Robust and Efficient Open-Set Test-Time Adaptation for Vision-Language Models**  
> Wei Luo\*, Yangfan Ou\*, Jin Deng, Zeshuai Deng, Xiquan Yan, Zhiquan Wen†, and Mingkui Tan†  
> *IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT)*, Vol. 36, No. 11, pp. 16963–16977, November 2026.  
> (\* Equal contribution. † Corresponding authors.)

[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-10.1109%2FTCSVT.2026.3717446-00629B.svg)](https://ieeexplore.ieee.org/document/11626173/)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTCSVT.2026.3717446-blue.svg)](https://doi.org/10.1109/TCSVT.2026.3717446)
[![arXiv](https://img.shields.io/badge/arXiv-2602.23653-b31b1b.svg)](https://arxiv.org/abs/2602.23653)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 1. Paper Information

- **Title:** ProtoDCS: Toward Robust and Efficient Open-Set Test-Time Adaptation for Vision-Language Models
- **Authors:** Wei Luo\*<sup>1,2</sup>, Yangfan Ou\*<sup>3</sup>, Jin Deng<sup>1</sup>, Zeshuai Deng<sup>3</sup>, Xiquan Yan<sup>4</sup>, Zhiquan Wen†<sup>3</sup>, and Mingkui Tan†<sup>2,3</sup>  
  <sub><sup>1</sup>South China Agricultural University &nbsp;·&nbsp; <sup>2</sup>Pazhou Laboratory &nbsp;·&nbsp; <sup>3</sup>South China University of Technology &nbsp;·&nbsp; <sup>4</sup>Hunan Normal University</sub>  
  <sub>*Wei Luo and Yangfan Ou contributed equally to this work. †Corresponding authors: Zhiquan Wen, Mingkui Tan.</sub>
- **Journal:** *IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT)*, Vol. 36, No. 11, pp. 16963–16977, November 2026 (Early Access: July 27, 2026; Date of Current Version: October 30, 2026)
- **IEEE Xplore:** [https://ieeexplore.ieee.org/document/11626173/](https://ieeexplore.ieee.org/document/11626173/)
- **DOI (Paper & Supplementary Material):** [https://doi.org/10.1109/TCSVT.2026.3717446](https://doi.org/10.1109/TCSVT.2026.3717446)
- **arXiv Preprint:** [https://arxiv.org/abs/2602.23653](https://arxiv.org/abs/2602.23653)

---

## 2. Overview

Large-scale Vision-Language Models (VLMs) such as CLIP exhibit strong zero-shot generalization, yet real-world deployment frequently involves both **covariate distribution shift** and **semantic open-set shift**, where unlabeled online test streams mix covariate-shifted in-distribution (**csID**) samples and covariate-shifted out-of-distribution (**csOOD**) samples. Existing open-set test-time adaptation (OSTTA) approaches often suffer from brittle hard-threshold separation, overconfident predictions induced by entropy minimization, and prohibitive backbone fine-tuning overhead.

**ProtoDCS** (*Prototype-based Double-Check Separation*) addresses these challenges while keeping the VLM image and text encoders completely frozen:

1. **Double-Check Separation Mechanism:**
   - **First-Check:** Computes an openness score $S_{\text{open}}(x) = 1 - \max_k \cos(\mathbf{f}_v, \mathbf{p}_{t,k})$ from frozen CLIP features and applies dual dynamic percentile thresholds ($\Theta_a = Q_{30\%}, \Theta_b = Q_{60\%}$ over $|\mathcal{W}_c|=100$) to admit high-confidence candidates into a class-balanced diversity visual cache (Algorithm 2) and route trustworthy samples to temporary simulation.
   - **Final-Verification:** Fits a sliding-window two-component Gaussian Mixture Model (GMM, $|\mathcal{W}_g|=100$, $\Theta_p=0.5$, cold-start fallback $\Theta_c^{(0)}=0.7$) over refined openness scores to perform probabilistic csID/csOOD separation, mitigating the brittleness of rigid single-threshold decisions.
2. **Evidence-Driven Uncertainty-Aware Prototype Adaptation (EDUA):**
   - Replaces standard entropy minimization with an evidential Digamma Aleatoric Uncertainty (AU) + Epistemic Uncertainty (EU) objective ($\lambda_{\text{AU}}\text{AU} + \text{EU}$) paired with a cross-modal InfoNCE alignment loss ($\lambda_{\text{align}}=0.2$).
   - Restricts optimization strictly to lightweight per-sample zero-initialized text and visual prototype residuals ($\Delta \mathbf{P}_t, \Delta \mathbf{P}_v$), avoiding backpropagation through the VLM encoders.
3. **Dual-Source Prediction & Asymmetric Prototype Evolution:**
   - Combines textual Softmax probabilities and visual prototype affinities in probability space ($\alpha=0.5, \beta=9.5$) for classification.
   - Updates global text prototypes strictly on confirmed csID samples passing an adaptive quality gate via conservative Cumulative Moving Average (CMA) with L2 renormalization, while discarding temporary residuals for rejected csOOD samples.

---

## 3. Framework

For the complete visual architecture diagram, please refer to **Figure 2** in the published paper on [IEEE Xplore](https://ieeexplore.ieee.org/document/11626173/) or the [arXiv preprint](https://arxiv.org/abs/2602.23653).

```text
Unlabeled Test Stream (csID + csOOD)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Frozen CLIP Encoders  ──►  Text Prototypes (P_t) & Visual Cache (P_v)   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 1 · First-Check                                                   │
│   Openness score S_open(x) = 1 - max_k cos(f_v, p_{t,k})                │
│   • S_open(x) < Θ_a (30%)  ──► Diversity-aware visual cache (Alg. 2)    │
│   • S_open(x) < Θ_b (60%)  ──► Trustworthy sample routing to Stage 2    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2 · Evidence-Driven Temporary Prototype Simulation (EDUA)         │
│   Optimize per-sample zero-init prototype residuals (ΔP_t, ΔP_v) via    │
│   L = λ_AU · AU_digamma + EU + λ_align · L_InfoNCE  ──► refined S_open  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3 · Final-Verification (Sliding-Window 2-Component GMM)           │
│   Probabilistic csID / csOOD verification (|W_g|=100, Θ_p=0.5)          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 4 · Dual-Source Prediction & Asymmetric Prototype Evolution       │
│   • Confirmed csID ──► Probability-space fusion + quality-gated CMA     │
│   • Rejected csOOD ──► Open-set rejection (temporary residuals dropped) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Installation

### Environment Setup

Python 3.10 and PyTorch (CUDA-enabled GPU recommended for full dataset evaluation; CPU is supported for unit tests and cached feature runs) are recommended.

```bash
conda create -n protodcs python=3.10 -y
conda activate protodcs

# Install PyTorch matching your CUDA toolkit (example for CUDA 12.1)
pip install torch torchvision

# Install remaining Python dependencies
pip install -r requirements.txt
```

> **Note on dependencies:** `requirements.txt` includes `matplotlib` and `gdown` because they are imported at the top level in `utils.py` and `datasets/utils.py`.

### Pretrained CLIP Weights

Standard OpenAI CLIP weights (`ViT-B/16` and `RN50`) are downloaded automatically by `clip/clip.py` on first run and cached under `~/.cache/clip/`. If running in an offline environment, place `ViT-B-16.pt` / `RN50.pt` in `~/.cache/clip/` beforehand.

### Quick CPU Verification

Verify core algorithm invariants (Digamma AU/EU, Algorithm 2 diversity cache, Eq. 11 probability fusion, strict OOD isolation, causal prefix invariance, and YAML configs) without requiring a GPU or datasets:

```bash
python tests/test_protodcs.py
```

---

## 5. Dataset Preparation

This repository does **not** distribute dataset files or model weights. Please obtain the public benchmarks from their official sources:

- **Open-Set Corrupted Benchmarks:**
  - [CIFAR-10-C & CIFAR-100-C](https://github.com/hendrycks/robustness) (Hendrycks & Dietterich, ICLR 2019; corruption severity level 5)
  - [SVHN](https://ufldl.stanford.edu/housenumbers/) corrupted to SVHN-C (severity level 5, matching standard corruption transforms)
  - [Tiny-ImageNet-C](https://github.com/hendrycks/robustness) & [ImageNet-O](https://github.com/hendrycks/natural-adv-examples) corrupted to 64×64 ImageNet-O-C (severity level 5)
- **Closed-Set Natural Distribution Shift Benchmarks:**
  - [ImageNet](https://www.image-net.org/), [ImageNet-A](https://github.com/hendrycks/natural-adv-examples), [ImageNet-V2](https://github.com/modestyachts/ImageNetV2), [ImageNet-R](https://github.com/hendrycks/imagenet-r), and [ImageNet-Sketch](https://github.com/HaohanWang/ImageNet-Sketch)

Organize your dataset root directory (default `--data-root ./dataset/`) as expected by the loaders in `datasets/`:

```text
dataset/
├── cifar10c/
│   └── test/
│       └── <class_name>/                 # e.g., airplane/, ..., truck/ (filenames prefixed with "<corruption>_")
├── cifar100c/
│   └── test/
│       └── <class_name>/                 # 100 CIFAR-100 class folders (filenames prefixed with "<corruption>_")
├── svhn-c/
│   └── <0..9>/                           # 10 digit folders (filenames prefixed with "<corruption>_")
├── Tiny-ImageNet-C/
│   ├── tiny_imagenet_200_wnids.txt
│   ├── classnames.txt
│   └── <corruption>/5/<wnid>/            # 15 corruptions, severity 5
├── ImageNet-O-64x64-C/
│   └── <corruption>/5/<wnid>/            # 15 corruptions, severity 5
├── imagenet/
│   └── images/                           # torchvision ImageNet val split structure
├── imagenet-adversarial/
│   ├── classnames.txt
│   └── imagenet-a/<wnid>/
├── imagenetv2/
│   ├── classnames.txt
│   └── imagenetv2-matched-frequency-format-val/<0..999>/
├── imagenet-rendition/
│   ├── classnames.txt
│   └── imagenet-r/<wnid>/
└── imagenet-sketch/
    ├── classnames.txt
    └── images/<wnid>/
```

---

## 6. Usage & Configuration

Run all commands from the **repository root** so relative prompt paths (`./gpt3_prompts/*.json`) and config paths (`./configs/*.yaml`) resolve cleanly. Pass `--data-root /path/to/your/dataset` if your datasets are not placed under `./dataset/`.

### Configuration Overview

All YAML files under `configs/` share the unified hyperparameter configuration from the IEEE TCSVT 2026 paper:

- **Visual Cache & Dual-Source Fusion:** `shot_capacity = 5`, `alpha = 0.5`, `beta = 9.5`, `similarity_threshold = 0.9`
- **First-Check:** `window_size_ab = 100`, `percentile_a = 30.0`, `percentile_b = 60.0`, updated every step (`update_ab_every_n_steps = 1`)
- **EDUA Optimization:** `AdamW` with `lr_text = 2.5e-4`, `lr_image = 7.5e-3`, `eps = 1e-3`, `weight_decay = 0.1`, `lambda_au = 1.0`, `lambda_align = 0.2`, `infonce_temp = 0.01`
- **Final-Verification GMM:** `window_size_c = 100`, `gmm_refit_interval = 100`, `gmm_ood_probability_threshold = 0.5`, `fallback_os_threshold = 0.7`
- **View Augmentation Protocol (`utils.py`):** `ood1..ood15` (CIFAR-10-C) and `I/A/V/R/S` (ImageNet shifts) use 64-view AugMix (`n_views = 63` + original view, selecting the lowest-entropy 10% views); `ood100c1..ood100c15` (CIFAR-100-C) and `tiny1..tiny15` (Tiny-ImageNet-C) use single-view evaluation.

### Open-Set Test-Time Adaptation

**CIFAR-10-C + SVHN-C (15 corruptions, ViT-B/16, 3 seeds):**
```bash
python run_protodcs.py \
  --config ./configs/ood-cifar10.yaml \
  --datasets "ood1/ood2/ood3/ood4/ood5/ood6/ood7/ood8/ood9/ood10/ood11/ood12/ood13/ood14/ood15" \
  --backbone ViT-B/16 \
  --data-root ./dataset/ \
  --seeds 42 100 2026
```

**CIFAR-10-C + SVHN-C (15 corruptions, ResNet-50, 3 seeds):**
```bash
python run_protodcs.py \
  --config ./configs/ood-cifar10.yaml \
  --datasets "ood1/ood2/ood3/ood4/ood5/ood6/ood7/ood8/ood9/ood10/ood11/ood12/ood13/ood14/ood15" \
  --backbone RN50 \
  --data-root ./dataset/ \
  --seeds 42 100 2026
```
> **Note on RN50 view protocol:** By default, `utils.py` (`build_test_data_loader`) applies 64-view AugMix (`get_preprocess()`) to `ood1..ood15` for both `ViT-B/16` and `RN50`. The `RN50` reference row in Section 7 reports verified single-view (`1-view`) evaluation (passing the standard CLIP `preprocess` directly without 64-view AugMix).

**CIFAR-100-C + SVHN-C (15 corruptions, ViT-B/16, 3 seeds):**
```bash
python run_protodcs.py \
  --config ./configs/ood-cifar100.yaml \
  --datasets "ood100c1/ood100c2/ood100c3/ood100c4/ood100c5/ood100c6/ood100c7/ood100c8/ood100c9/ood100c10/ood100c11/ood100c12/ood100c13/ood100c14/ood100c15" \
  --backbone ViT-B/16 \
  --data-root ./dataset/ \
  --seeds 42 100 2026
```

**Tiny-ImageNet-C + ImageNet-O-C (15 corruptions, ViT-B/16, 3 seeds):**
```bash
python run_protodcs.py \
  --config ./configs/ood-tiny.yaml \
  --datasets "tiny1/tiny2/tiny3/tiny4/tiny5/tiny6/tiny7/tiny8/tiny9/tiny10/tiny11/tiny12/tiny13/tiny14/tiny15" \
  --backbone ViT-B/16 \
  --data-root ./dataset/ \
  --seeds 42 100 2026
```

### Closed-Set Natural Distribution Shifts

**ImageNet / ImageNet-A / ImageNet-V2 / ImageNet-R / ImageNet-Sketch (ViT-B/16):**
```bash
python run_protodcs.py \
  --config ./configs \
  --datasets "I/A/V/R/S" \
  --backbone ViT-B/16 \
  --data-root ./dataset/ \
  --seeds 42 100 2026
```

> **Note:** `datasets/imagenet_sketch.py` reads `<data_root>/imagenet-sketch/images/`; if your extracted ImageNet-Sketch directory is named `sketch/`, symlink or rename it to `images/`.

---

## 7. Benchmark Results

The table below reports both the **Paper Reported** values from IEEE TCSVT 2026 (Tables I–III) and **This Implementation** verified reference results averaged over all 15 severity-5 corruptions across 3 random seeds (`42, 100, 2026`, mean ± std):

| Benchmark (15 Corruptions) | Source | Views | Acc (%) | AUROC (%) | FPR95 (%) | OSCR (%) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10-C** (ViT-B/16) | Paper Reported (Table I) | 64-view | `67.37 ± 0.53` | `95.44 ± 0.02` | `24.34 ± 0.07` | `65.95 ± 0.47` |
| | This Implementation | 64-view | `68.74 ± 0.24` | `95.69 ± 0.10` | `23.13 ± 0.57` | `67.52 ± 0.25` |
| **CIFAR-100-C** (ViT-B/16) | Paper Reported (Table I) | 1-view | `37.44 ± 0.20` | `76.29 ± 0.02` | `75.10 ± 0.01` | `33.55 ± 0.15` |
| | This Implementation | 1-view | `38.34 ± 0.08` | `76.96 ± 0.10` | `78.94 ± 0.12` | `34.53 ± 0.10` |
| **Tiny-ImageNet-C** (ViT-B/16) | Paper Reported (Table III) | 1-view | `31.15 ± 0.17` | `58.04 ± 0.02` | `92.08 ± 0.06` | `23.74 ± 0.12` |
| | This Implementation | 1-view | `31.61 ± 0.02` | `58.16 ± 0.04` | `92.50 ± 0.07` | `24.23 ± 0.01` |
| **CIFAR-10-C** (RN50) | Paper Reported (Table II) | 64-view | `43.95 ± 0.43` | `77.19 ± 0.56` | `82.35 ± 0.55` | `37.20 ± 0.42` |
| | This Implementation | 1-view | `41.60 ± 0.29` | `74.87 ± 0.18` | `81.11 ± 0.42` | `34.69 ± 0.34` |

> **Scope Note:** Reference numbers for *This Implementation* reflect verified evaluations under the exact view-count protocol listed in the **Views** column (`64-view` AugMix for CIFAR-10-C ViT-B/16; `1-view` for CIFAR-100-C, Tiny-ImageNet-C, and CIFAR-10-C RN50). Note that the default `ood1..ood15` command in Section 6 uses 64-view AugMix (`utils.py`), and 64-view RN50 is not separately tabulated above. Minor differences from published figures (such as FPR95 on CIFAR-100-C or closed-set ImageNet rejection under an active 2-component GMM) can occur depending on evaluation protocol and random stream ordering.

---

## 8. Citation

If you find this repository or our paper helpful in your research, please cite the official IEEE TCSVT publication:

```bibtex
@article{luo2026protodcs,
  author  = {Luo, Wei and Ou, Yangfan and Deng, Jin and Deng, Zeshuai and Yan, Xiquan and Wen, Zhiquan and Tan, Mingkui},
  title   = {{ProtoDCS}: Toward Robust and Efficient Open-Set Test-Time Adaptation for Vision-Language Models},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  volume  = {36},
  number  = {11},
  pages   = {16963--16977},
  month   = nov,
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3717446}
}
```

---

## 9. Acknowledgements and License

### Acknowledgements

This codebase builds upon several open-source Vision-Language Model and Test-Time Adaptation repositories. We sincerely thank the authors of:

- [OpenAI CLIP](https://github.com/openai/CLIP) (MIT License) — `clip/` backbone and BPE tokenizer
- [DPE-CLIP](https://github.com/zhangce01/DPE-CLIP) (MIT License) — dual prototype residual scaffolding and dataset pipeline
- [TDA](https://github.com/kdiAAA/TDA) (MIT License) & [CoOp / Dassl](https://github.com/KaiyangZhou/CoOp) (MIT License) — dataset utilities and loaders
- [CuPL](https://github.com/sarahpratt/CuPL) (MIT License) — GPT-3 class prompt files under `gpt3_prompts/`
- [AugMix](https://github.com/google-research/augmix) (Apache License 2.0) — augmentation operators in `datasets/augmix_ops.py`

### License

The ProtoDCS code in this repository is released under the [MIT License](LICENSE). Third-party components retain their original copyrights and licenses as detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (notably, `datasets/augmix_ops.py` is licensed under the Apache License, Version 2.0, Copyright 2019 Google LLC).

### Contact

For questions regarding the paper or code, please open a GitHub issue or contact Yangfan Ou (`swouyangfan@163.com`).
