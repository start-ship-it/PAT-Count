# PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration

<img width="5743" height="4600" alt="Figure1_final1_01" src="https://github.com/user-attachments/assets/91084a42-adc4-4896-9a4d-c5e8242aac56" />

## 1. Dataset Preparation

### Overview & Stratified Split
We evaluate **PAT-Count** on the **[AGAR](https://neurosys.com/agar)** (*Annotated Germs for Automated Recognition*) microbial colony benchmark. Following the official protocol, uncountable plates and invalid annotations are excluded, yielding **13,489** valid plates (**337,497** annotated colonies) across four imaging conditions (`bright`, `dark`, `vague`, and `lower-resolution`).

All valid plates are partitioned into **Train / Validation / Test** splits at an **8:1:1** ratio via subset-stratified sampling with a fixed random seed (`42`):

| Split | Plates | Colonies | Breakdown / Notes |
| :--- | :---: | :---: | :--- |
| **Train** | 10,789 | 270,727 | Stage-1 YOLO26n & Stage-2 Clean-Semantic LoRA (${\lvert}\mathcal{D}{\rvert} = 2,756$) |
| **Val ($\mathcal{V}$)** | 1,348 | 32,124 | Zero-leakage calibration ($\theta^{\ast}, \tau^{\ast}$; ${\lvert}\mathcal{V}_2{\rvert} = 1,311$) |
| **Test ($\mathcal{T}$)** | 1,352 | 34,646 | `Bright` (131) · `Dark` (663) · `Vague` (88) · `LowRes` (470) |
| **Total** | **13,489** | **337,497** | Single-class colony detection (`0: colony`) |

---

### Download Links
You can obtain the raw AGAR dataset (or our preprocessed YOLO-format splits) from either **Hugging Face** or **ModelScope**:

* **Hugging Face:** [🤗 AGAR Dataset Mirror](https://huggingface.co/datasets/leodriesch/agar/tree/main)
* **ModelScope:** [🤖 AGAR Dataset Mirror](https://www.modelscope.cn/datasets/OmniData/AGAR/files)

---

### Data Preprocessing & Directory Structure
1. Extract the raw images (`.jpg`) and annotation files (`.json`) into `./data/AGAR/raw/extracted_data/dataset`.
2. Run the conversion script to filter uncountable plates, perform the stratified `8:1:1` split, and generate YOLO-format labels and `agar_dataset.yaml`:

```bash
python stage1/convert_agar_to_yolo.py
```

## 2. Stage-1 Detector: Environment, Weights & Training

### 2.1 Environment Setup
Create a clean Conda environment and install PyTorch (with CUDA support), `ultralytics`, and the required vision and scientific computing dependencies:
```bash
conda create -n pat-count python=3.10 -y
conda activate pat-count
# Install PyTorch matching your CUDA version (e.g., CUDA 12.1 / 12.8)
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
# Install Ultralytics (with YOLO26 support) and core utilities
pip install ultralytics opencv-python numpy pandas scikit-learn matplotlib tqdm
```
---

### 2.2 Model Weights
* **Pretrained Backbone (`yolo26n.pt`):** Automatically downloaded by `ultralytics` when launching the training script.
* **Fine-Tuned Stage-1 Weights (`best.pt`):** To skip Stage-1 training and proceed directly to proposal routing or Stage-2 adjudication, download our AGAR-trained `YOLO26n` checkpoint and place it under `weights/yolo26n.pt`:
  * [YOLO26](https://github.com/ultralytics/yolo26) [yolo26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n)
---

### 2.3 Training & Proposal Routing
1. Run end-to-end supervised fine-tuning on the converted AGAR dataset:

```bash
python stage1/train_yolo.py
```
### 2.2 Model Weights
* **Stage-1 `YOLO26n` Checkpoint (~10 MB):** Included directly in this repository at `weights/yolo26n_best.pt` for out-of-the-box inference.
* **Stage-2 `Clean-Semantic LoRA` Adapters:** Download our AGAR-adapted `Qwen3-VL-8B-Instruct` LoRA weights and place them under `PAT_Count/pat_a_ckpt_clean_single.zip` `PAT_Count/pat_a_ckpt_clean_triplet.zip`:
  * **Hugging Face:** [🤗 Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
  * **Hugging Face:** [🤗 PAT_Count](https://huggingface.co/starttt/PAT_Count/tree/main)
  * **ModelScope:** [🤖 Qwen3-VL-8B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct/files)
