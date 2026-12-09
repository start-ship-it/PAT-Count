# PAT-Count: A Prior-Aware Triplet Counting Framework for Microbial Colony Enumeration

<img width="100%" height="100%" alt="Figure1_final1_01" src="https://github.com/user-attachments/assets/91084a42-adc4-4896-9a4d-c5e8242aac56" />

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
  * **Hugging Face:** [🤗 Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) [🤗 PAT_Count](https://huggingface.co/starttt/PAT_Count/tree/main)
  * **ModelScope:** [🤖 Qwen3-VL-8B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct/files)

## 3. Main Results on AGAR Benchmark

Quantitative comparison between **PAT-Count** and representative object detectors across five architectural families on the held-out AGAR test set ($\lvert\mathcal{T}\rvert = 1,352$ plates, $34,646$ colonies). The **best** and <u>second-best</u> results in each column are highlighted in **bold** and <u>underlined</u>, respectively.
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)([🤗 grounding-dino-base](https://www.modelscope.cn/models/muse/grounding-dino-base/files)) [Faster R-CNN](https://github.com/ShaoqingRen/faster_rcnn) [FCOS](https://github.com/tianzhi0549/FCOS) [RT-DETR](https://github.com/lyuwenyu/RT-DETR) [CenterNet](https://github.com/xingyizhou/CenterNet) 
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="4" align="center">Global&nbsp;Counting</th>
      <th colspan="3" align="center">Detection&nbsp;Fidelity</th>
      <th colspan="4" align="center">Official&nbsp;Subset&nbsp;MAE</th>
    </tr>
    <tr>
      <th align="center">MAE&nbsp;↓</th>
      <th align="center">RMSE&nbsp;↓</th>
      <th align="center">sMAPE(%)&nbsp;↓</th>
      <th align="center"><i>R</i><sup>2</sup>&nbsp;↑</th>
      <th align="center">Precision&nbsp;↑</th>
      <th align="center">Recall&nbsp;↑</th>
      <th align="center"><i>F</i><sub>1</sub>&#8209;score&nbsp;↑</th>
      <th align="center">Bright&nbsp;↓</th>
      <th align="center">Dark&nbsp;↓</th>
      <th align="center">Vague&nbsp;↓</th>
      <th align="center">LowRes&nbsp;↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Grounding&nbsp;DINO</td>
      <td align="center">12.6642</td>
      <td align="center">28.9430</td>
      <td align="center">72.47</td>
      <td align="center">0.3407</td>
      <td align="center">0.7128</td>
      <td align="center">0.6070</td>
      <td align="center">0.6557</td>
      <td align="center">26.3664</td>
      <td align="center">14.1493</td>
      <td align="center">12.5682</td>
      <td align="center">6.7681</td>
    </tr>
    <tr>
      <td align="left">Faster&nbsp;R&#8209;CNN</td>
      <td align="center">10.5969</td>
      <td align="center">25.7561</td>
      <td align="center">55.85</td>
      <td align="center">0.4779</td>
      <td align="center">0.6372</td>
      <td align="center">0.4060</td>
      <td align="center">0.4960</td>
      <td align="center">19.7786</td>
      <td align="center">11.1855</td>
      <td align="center">11.1477</td>
      <td align="center">7.1043</td>
    </tr>
    <tr>
      <td align="left">FCOS</td>
      <td align="center">2.9689</td>
      <td align="center">10.8190</td>
      <td align="center">21.90</td>
      <td align="center">0.9079</td>
      <td align="center">0.8862</td>
      <td align="center">0.8607</td>
      <td align="center">0.8733</td>
      <td align="center">8.8092</td>
      <td align="center">2.9985</td>
      <td align="center">3.2159</td>
      <td align="center">1.2532</td>
    </tr>
    <tr>
      <td align="left">RT&#8209;DETR</td>
      <td align="center">2.9342</td>
      <td align="center">7.3938</td>
      <td align="center">13.13</td>
      <td align="center">0.9570</td>
      <td align="center">0.9182</td>
      <td align="center">0.8429</td>
      <td align="center">0.8789</td>
      <td align="center">5.1298</td>
      <td align="center">3.2127</td>
      <td align="center">2.7045</td>
      <td align="center">1.9723</td>
    </tr>
    <tr>
      <td align="left">CenterNet</td>
      <td align="center">1.7130</td>
      <td align="center">7.4815</td>
      <td align="center">7.98</td>
      <td align="center">0.9559</td>
      <td align="center">0.9179</td>
      <td align="center">0.8946</td>
      <td align="center">0.9061</td>
      <td align="center">5.7099</td>
      <td align="center">1.6229</td>
      <td align="center">0.9659</td>
      <td align="center">0.8660</td>
    </tr>
    <tr>
      <td align="left">YOLOv12n</td>
      <td align="center">0.6783</td>
      <td align="center">3.5210</td>
      <td align="center">3.34</td>
      <td align="center">0.9902</td>
      <td align="center">0.9671</td>
      <td align="center">0.9691</td>
      <td align="center">0.9681</td>
      <td align="center">1.2901</td>
      <td align="center">0.7466</td>
      <td align="center">0.5909</td>
      <td align="center">0.4277</td>
    </tr>
    <tr>
      <td align="left">YOLOv11n</td>
      <td align="center"><u>0.6428</u></td>
      <td align="center">3.5247</td>
      <td align="center"><b>2.41</b></td>
      <td align="center">0.9902</td>
      <td align="center">0.9683</td>
      <td align="center">0.9700</td>
      <td align="center">0.9691</td>
      <td align="center"><b>1.1603</b></td>
      <td align="center"><u>0.7330</u></td>
      <td align="center">0.5568</td>
      <td align="center"><u>0.3872</u></td>
    </tr>
    <tr>
      <td align="left">YOLO26n</td>
      <td align="center">0.6590</td>
      <td align="center"><u>3.4589</u></td>
      <td align="center">3.14</td>
      <td align="center"><u>0.9906</u></td>
      <td align="center"><u>0.9692</u></td>
      <td align="center"><b>0.9713</b></td>
      <td align="center"><u>0.9703</u></td>
      <td align="center"><u>1.2443</u></td>
      <td align="center">0.7391</td>
      <td align="center"><u>0.5114</u></td>
      <td align="center">0.4106</td>
    </tr>
    <tr>
      <td align="left"><b>PAT&#8209;Count&nbsp;(Ours)</b></td>
      <td align="center"><b>0.6228</b></td>
      <td align="center"><b>3.4453</b></td>
      <td align="center"><u>2.64</u></td>
      <td align="center"><b>0.9907</b></td>
      <td align="center"><b>0.9715</b></td>
      <td align="center"><u>0.9707</u></td>
      <td align="center"><b>0.9711</b></td>
      <td align="center">1.2824</td>
      <td align="center"><b>0.6817</b></td>
      <td align="center"><b>0.4886</b></td>
      <td align="center"><b>0.3809</b></td>
    </tr>
  </tbody>
</table>

### Key Takeaways
* **Overall Counting & Detection Gains:** Over the Stage-1 `YOLO26n` baseline, **PAT-Count** reduces global MAE by **5.49%** (`0.6590` $\rightarrow$ `0.6228`, Wilcoxon $p < 0.01$) and sMAPE by **15.92%** (`3.14%` $\rightarrow$ `2.64%`, $p < 0.01$), ranking first in global MAE, RMSE, $R^2$, Precision, and $F_1$-score.
* **Challenging Imaging Regimes:** Achieves the lowest MAE across all three visually degraded partitions—**Dark** (`-7.77%`), **Vague** (`-4.46%`), and **LowRes** (`-7.23%`).

---
