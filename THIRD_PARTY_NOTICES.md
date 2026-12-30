# Third-Party Notices and Licenses

The original ProtoDCS code authored by the ProtoDCS authors is licensed under the MIT License (see [LICENSE](LICENSE)). This repository also includes unmodified or adapted third-party open-source files, each of which remains governed by its respective original copyright and license:

---

## 1. AugMix (`datasets/augmix_ops.py`)
- **Upstream Project:** Google Research AugMix (`https://github.com/google-research/augmix`)
- **Copyright:** Copyright 2019 Google LLC
- **License:** Apache License, Version 2.0 (`https://www.apache.org/licenses/LICENSE-2.0`)
- **Status:** Preserved verbatim with its original Apache-2.0 license header in `datasets/augmix_ops.py`.

## 2. OpenAI CLIP (`clip/`)
- **Files:** `clip/__init__.py`, `clip/clip.py`, `clip/model.py`, `clip/simple_tokenizer.py`, `clip/bpe_simple_vocab_16e6.txt.gz`
- **Upstream Project:** OpenAI CLIP (`https://github.com/openai/CLIP`)
- **Copyright:** Copyright (c) 2021 OpenAI
- **License:** MIT License

## 3. DPE-CLIP, TDA, and CoOp / Dassl Dataset & Utility Scaffolding
- **Files:** `utils.py` (scaffolding & helpers), `datasets/utils.py`, `datasets/imagenet.py`, `datasets/imagenet_a.py`, `datasets/imagenet_r.py`, `datasets/imagenet_sketch.py`, `datasets/imagenetv2.py`, and fine-grained dataset loaders in `datasets/`
- **Upstream Projects:**
  - DPE-CLIP (`https://github.com/zhangce01/DPE-CLIP`) — MIT License
  - TDA (`https://github.com/kdiAAA/TDA`) — MIT License
  - CoOp / Dassl (`https://github.com/KaiyangZhou/CoOp`, `https://github.com/KaiyangZhou/Dassl.pytorch`) — MIT License

## 4. CuPL Prompt Files (`gpt3_prompts/`)
- **Files:** `gpt3_prompts/CuPL_prompts_cifar10.json`, `gpt3_prompts/CuPL_prompts_cifar100.json`, `gpt3_prompts/CuPL_prompts_imagenet.json`
- **Upstream Project:** CuPL (`https://github.com/sarahpratt/CuPL`)
- **License:** MIT License

## 5. External Python Dependencies
External libraries listed in `requirements.txt` (including `torch`, `torchvision`, `numpy`, `scipy`, `scikit-learn`, `pyyaml`, `tqdm`, `pillow`, `ftfy`, `regex`, `info-nce-pytorch`, `open-clip-torch`, `matplotlib`, and `gdown`) are installed separately via package managers and remain subject to their respective upstream licenses.
