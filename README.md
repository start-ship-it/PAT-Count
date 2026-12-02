# PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Official repository for **"PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration"**.

**Authors:** Jiaqi Zhao, Qi Wu, and Weibin Zhou\*  
**Affiliation:** College of Electronic Information and Automation, Tianjin University of Science and Technology, Tianjin, China

---

## Overview

Lightweight pure-vision detectors (e.g., YOLO) offer high-throughput microbial colony enumeration on agar plates, but suffer from false positives on agar artifacts (bubbles, scratches, printed markings, rim reflections) and false negatives on faint colonies. Conversely, deploying Multimodal Large Language Models (MLLMs) directly for dense colony counting faces severe domain shift, autoregressive decoding latency, and duplicate-box label conflicts.

**PAT-Count** decouples dense localization, domain-adapted semantic verification, and spatial deduplication into a two-stage cascaded framework:

1. **Confidence-Aware Routing (Stage-1):** A lightweight **YOLO26n** detector ($\mathrm{NMS\ IoU} = 0.50$) partitions proposals into discarded background ($\mathcal{S}_1$), confirmed colonies ($\mathcal{S}_3$), and a compact ambiguous band ($\mathcal{S}_2$, default $[\tau_1, \tau_2) = [0.10, 0.50)$), allowing **68.8%** of plates to bypass MLLM inference entirely.
2. **Scale-Aligned Intra-Dish Triplets:** For each ambiguous candidate in $\mathcal{S}_2$, a triplet $T_i = (I_i^+, I_i^-, I_i^q)$ pairs a confirmed colony, pure agar background, and the target query from the *same plate* under a unified context-scaling rule ($\gamma = 1.8, r_0 = 44, S = 224$) to mitigate inter-plate illumination and appearance shifts.
3. **Clean-Semantic LoRA & Single-Step Prefill (Stage-2):** Overlapping duplicate proposals are filtered out during training ($\delta = 0.05$) to eliminate label conflicts. We adapt **Qwen3-VL-8B-Instruct** (`bfloat16`) with a frozen ViT encoder and LoRA ($k=16, \alpha=32$) on the Merger and LLM projections, merge the adapters into the base weights for zero inference overhead, and extract pre-softmax binary logits (`A`: ID 32, `B`: ID 33) in a **single forward prefill pass** without KV-caching or autoregressive decoding.
4. **Spatial-Gated Probabilistic Scoring:** A two-stage zero-leakage validation calibration orthogonally fuses Stage-1 visual confidence, geometric overlap $u_i$, and spatial-gated semantic probability $(1 - u_i)q_i$ to render the final plate count.

<!-- Uncomment the line below after uploading your architecture figure to assets/framework.png -->
<!-- ![PAT-Count Framework](assets/framework.png) -->

---

## Main Results on AGAR Benchmark

Evaluated on the held-out AGAR test set ($|\mathcal{T}| = 1{,}352$ plates, $34{,}646$ colonies; 8:1:1 split, seed 42):

### 1. Counting Accuracy & Detection Fidelity

| Method | MAE $\downarrow$ | RMSE $\downarrow$ | sMAPE (%) $\downarrow$ | $R^2$ $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ | $F_1$-score $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Grounding DINO (Zero-Shot) | 12.6642 | 28.9430 | 72.47 | 0.3407 | 0.7128 | 0.6070 | 0.6557 |
| Faster R-CNN | 10.5969 | 25.7561 | 55.85 | 0.4779 | 0.6372 | 0.4060 | 0.4960 |
| FCOS | 2.9689 | 10.8190 | 21.90 | 0.9079 | 0.8862 | 0.8607 | 0.8733 |
| RT-DETR | 2.9342 | 7.3938 | 13.13 | 0.9570 | 0.9182 | 0.8429 | 0.8789 |
| CenterNet | 1.7130 | 7.4815 | 7.98 | 0.9559 | 0.9179 | 0.8946 | 0.9061 |
| YOLOv12n | 0.6783 | 3.5210 | 3.34 | 0.9902 | 0.9671 | 0.9691 | 0.9681 |
| YOLOv11n | 0.6428 | 3.5247 | **2.41** | 0.9902 | 0.9683 | 0.9700 | 0.9691 |
| YOLO26n (Stage-1 Baseline) | 0.6590 | 3.4589 | 3.14 | 0.9906 | 0.9692 | **0.9713** | 0.9703 |
| **PAT-Count (Ours)** | **0.6228** | **3.4453** | 2.64 | **0.9907** | **0.9715** | 0.9707 | **0.9711** |

- **Statistical Significance:** Wilcoxon signed-rank test confirms significant reductions over YOLO26n in MAE ($p = 9.33 \times 10^{-3}$) and sMAPE ($p = 5.88 \times 10^{-3}$). Exact McNemar test on $\mathcal{S}_2$ confirms significant box-level gains ($131$ fixed vs. $70$ degraded, $p = 2.02 \times 10^{-5}$).
- **Discriminative Power:** Stage-2 achieves **0.9008** Pure-Artifact Test AUROC on $\mathcal{S}_2$.

### 2. Efficiency & Accuracy–Latency Trade-off

Measured on a single GPU under `bfloat16` single-step prefill (evaluation batch size 8; Stage-1 mean latency 95.29 ms/img; Stage-2 peak VRAM 17.36 GB for Triplet):

| Variant / Routing Band | $|\mathcal{S}_2|$ Routed | Stage-2 (ms/img) | Total (ms / FPS) | MAE $\downarrow$ | sMAPE (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLO26n@0.25 | 0 (0.0%) | 0.00 | 95.29 / 10.49 | 0.6590 | 3.14 |
| Single $[0.10, 0.50)$ | 1,651 (100.0%) | 47.76 | 143.05 / 6.99 | 0.6317 | 2.66 |
| Triplet $[0.20, 0.35)$ | 470 (28.5%) | 28.98 | 124.27 / 8.05 | 0.6265 | 2.83 |
| Triplet $[0.15, 0.45)$ | 1,056 (64.0%) | 65.11 | 160.40 / 6.23 | **0.6161** | **2.63** |
| **Triplet $[0.10, 0.50)$ (Default)** | 1,651 (100.0%) | 101.80 | 197.08 / 5.07 | 0.6228 | 2.64 |

---

## Installation

```bash
git clone https://github.com/start-ship-it/PAT-Count.git
cd PAT-Count

conda create -n patcount python=3.10 -y
conda activate patcount

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
pip install ultralytics transformers peft accelerate qwen-vl-utils scikit-learn scipy opencv-python pillow
```

---

## Dataset Preparation

1. Download the official **AGAR** microbial colony dataset from the [AGAR dataset page](https://agar.neurosys.com/).
2. Filter officially uncountable plates and invalid annotations to obtain the $13{,}489$ valid plates ($337{,}497$ colonies).
3. Split the dataset into `train` ($10{,}789$), `val` ($1{,}348$), and `test` ($1{,}352$) at an `8:1:1` ratio using random seed `42`, covering the four official subsets (`Bright`, `Dark`, `Vague`, `LowRes`).

---

## Pipeline & Usage

> **Note:** Full training, calibration, and evaluation scripts are being organized and will be released upon acceptance.

The end-to-end PAT-Count workflow consists of four stages:

1. **Stage-1 Training (YOLO26n):** Train YOLO26n at $1024 \times 1024$ resolution for 100 epochs (batch size 16, initial lr 0.01, $\mathrm{NMS\ IoU} = 0.50$).
2. **Clean-Semantic Dataset Construction:** Extract training proposals over $[\tau_1^{\mathrm{tr}}, \tau_2^{\mathrm{tr}}) = [0.08, 0.55)$, apply overlap filtering ($\max_{g \in \mathcal{G}} \mathrm{IoU}(b_i, g) < 0.05$) to remove duplicate boxes, and build $224 \times 224$ intra-dish triplets with $D_4$ augmentations.
3. **Stage-2 Clean-Semantic LoRA & Weight Merging:** Fine-tune `Qwen3-VL-8B-Instruct` (frozen ViT, LoRA $k=16$, scaling factor 32, dropout 0.05, AdamW lr $1\times 10^{-4}$, class-weighted BCE $\lambda = 2.65$) and merge the adapters via $\mathbf{W}_{\mathrm{merged}} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$.
4. **Validation Calibration & Inference:** Fit $L_2$-regularized logistic regression ($C=1.0$) on $\mathcal{V}_2$ and grid-search $\tau^*$ on $\mathcal{V}$ to minimize validation MAE (calibrated parameters: $\boldsymbol{\alpha}^* = [+1.03, -0.63, +1.48]^\mathrm{T}, \beta^* = -0.26, \tau^* = 0.39$), then run frozen inference on the test set.

---

## Citation

If you find PAT-Count useful in your research, please consider citing:

```bibtex
@inproceedings{zhao2026patcount,
  title     = {PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration},
  author    = {Zhao, Jiaqi and Wu, Qi and Zhou, Weibin},
  booktitle = {International Conference on Image, Computer Vision and Machine Learning (ICICML)},
  year      = {2026}
}
```

---

## License & Contact

This project is released under the [MIT License](LICENSE).  
For questions or inquiries, please contact:
- Jiaqi Zhao: `wohanhan522@163.com`
- Weibin Zhou (Corresponding Author): `zhouweibin@tust.edu.cn`
