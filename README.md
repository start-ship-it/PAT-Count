# PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration

<img width="5743" height="4600" alt="Figure1_final1_01" src="https://github.com/user-attachments/assets/91084a42-adc4-4896-9a4d-c5e8242aac56" />

## 1. Dataset Preparation

### Overview & Stratified Split
We evaluate **PAT-Count** on the **AGAR** (*Annotated Germs for Automated Recognition*) microbial colony benchmark. Following the official protocol, uncountable plates and invalid annotations are excluded, yielding **13,489** valid plates (**337,497** annotated colonies) across four imaging conditions (`bright`, `dark`, `vague`, and `lower-resolution`).

All valid plates are partitioned into **Train / Validation / Test** splits at an **8:1:1** ratio via subset-stratified sampling with a fixed random seed (`42`):

| Split | Plates | Annotated Colonies | Breakdown / Notes |
| :--- | :---: | :---: | :--- |
| **Train** | 10,789 | 270,727 | Used for Stage-1 YOLO26n training & Stage-2 Clean-Semantic LoRA corpus ($\lvert\mathcal{D}\rvert = 2,756$) |
| **Validation ($\mathcal{V}$)** | 1,348 | 32,124 | Contains $\lvert\mathcal{V}_2\rvert = 1,311$ boundary proposals for zero-leakage calibration ($\theta^{\ast}, \tau^{\ast}$) |
| **Test ($\mathcal{T}$)** | 1,352 | 34,646 | `Bright` (131) · `Dark` (663) · `Vague` (88) · `LowRes` (470) |
| **Total** | **13,489** | **337,497** | Single-class detection (`0: colony`) |

---

### Download Links
You can obtain the raw AGAR dataset (or our preprocessed YOLO-format splits) from either **Hugging Face** or **ModelScope**:

* **Hugging Face:** [🤗 AGAR Dataset Mirror]([https://huggingface.co/datasets/<YOUR_HF_USERNAME>/<YOUR_AGAR_REPO>](https://huggingface.co/datasets/leodriesch/agar/tree/main))
* **ModelScope:** [🤖 AGAR Dataset Mirror]([https://modelscope.cn/datasets/<YOUR_MS_USERNAME>/<YOUR_AGAR_REPO>](https://www.modelscope.cn/datasets/OmniData/AGAR/files))

---

### Data Preprocessing & Directory Structure
1. Extract the raw images (`.jpg`) and annotation files (`.json`) into `./data/AGAR/raw/extracted_data/dataset`.
2. Run the conversion script to filter uncountable plates, perform the stratified `8:1:1` split, and generate YOLO-format labels and `agar_dataset.yaml`:

```bash
python scripts/0_convert_agar_to_yolo.py

