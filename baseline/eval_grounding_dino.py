import os
# 必须在导入 transformers / huggingface_hub 之前设置国内镜像加速
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import re
import inspect
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.ops import nms
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# ================= 配置区 =================
TEST_IMG_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format/images/test"
TEST_LABEL_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format/labels/test"

# Hugging Face 仓库 ID 及当前路径下的本地保存目录
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
LOCAL_MODEL_DIR = os.path.join(os.getcwd(), "grounding-dino-tiny")
MODEL_NAME = "Grounding DINO"

# Grounding DINO 文本提示词规范：必须全小写，且以英文句号结尾
TEXT_PROMPT = "microbial colony."

# 阈值配置（与其余基线保持 0.25 一致）
BOX_THRESH = 0.25
TEXT_THRESH = 0.25
NMS_IOU = 0.50       # 对重叠预测框做标准 NMS；若想完全关闭设为 None
IOU_THRESH = 0.50    # 检测级 Precision/Recall/F1 的匹配阈值

# 抽样可视化配置
VIS_DIR = "grounding_dino_vis"
VIS_NUM = 10
# ==========================================


def prepare_local_model(repo_id, local_dir):
    """确保模型权重下载到当前路径下的 local_dir 中，已存在则跳过下载"""
    config_file = os.path.join(local_dir, "config.json")
    has_weights = (
        os.path.exists(os.path.join(local_dir, "model.safetensors"))
        or os.path.exists(os.path.join(local_dir, "pytorch_model.bin"))
    )
    if os.path.exists(config_file) and has_weights:
        print(f"✅ 检测到本地权重，直接离线加载: {local_dir}")
        return local_dir

    print(f"⬇️ 正在下载 {repo_id} 到当前目录: {local_dir} ...")
    os.makedirs(local_dir, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        resume_download=True,
    )
    print(f"✅ 模型下载完成: {local_dir}")
    return local_dir


def get_agar_subset(filename):
    """根据 AGAR 官方 ID 区间划分客观子集"""
    match = re.search(r'(\d+)', filename)
    if not match:
        return "unknown"
    file_id = int(match.group(1))
    if 1 <= file_id <= 2088:
        return "bright"
    elif 2089 <= file_id <= 11737:
        return "dark"
    elif 11738 <= file_id <= 12731:
        return "vague"
    elif 12732 <= file_id <= 18000:
        return "lower-resolution"
    return "unknown"


def load_gt_boxes_xyxyn(filename):
    """读取 YOLO txt 标签并转为归一化 [x1, y1, x2, y2]"""
    txt_name = os.path.splitext(filename)[0] + ".txt"
    txt_path = os.path.join(TEST_LABEL_DIR, txt_name)
    if not os.path.exists(txt_path):
        return np.zeros((0, 4), dtype=np.float32)

    boxes = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def compute_iou_matrix(boxes1, boxes2):
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-8)


def match_predictions(pred_boxes, pred_confs, gt_boxes, iou_thresh=0.5):
    n_pred, n_gt = len(pred_boxes), len(gt_boxes)
    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0

    order = np.argsort(-pred_confs)
    pred_boxes = pred_boxes[order]
    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)

    matched_gt = set()
    tp = 0
    for i in range(n_pred):
        best_j = int(np.argmax(iou_mat[i]))
        if iou_mat[i, best_j] >= iou_thresh and best_j not in matched_gt:
            tp += 1
            matched_gt.add(best_j)

    return tp, n_pred - tp, n_gt - tp


def compute_all_metrics(preds, gt, subsets, total_tp, total_fp, total_fn):
    preds = np.array(preds, dtype=np.float64)
    gt = np.array(gt, dtype=np.float64)
    subsets = np.array(subsets)
    errors = preds - gt
    abs_errors = np.abs(errors)

    mae = np.mean(abs_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    denom = (np.abs(preds) + np.abs(gt)) / 2.0
    smape = 100.0 * np.mean(np.where(denom > 0, abs_errors / denom, 0.0))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-8)

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    subset_maes, subset_counts = {}, {}
    for cat in ["bright", "dark", "vague", "lower-resolution"]:
        mask = (subsets == cat)
        subset_counts[cat] = int(np.sum(mask))
        subset_maes[cat] = float(np.mean(abs_errors[mask])) if np.any(mask) else 0.0

    return {
        "MAE": mae, "RMSE": rmse, "sMAPE": smape, "R2": r2,
        "Precision": precision, "Recall": recall, "F1": f1,
        "subset_maes": subset_maes, "subset_counts": subset_counts,
    }


def post_process_compat(processor, outputs, input_ids, target_sizes, box_thresh, text_thresh):
    """兼容不同版本 transformers 的参数命名变化 (threshold vs box_threshold)"""
    sig = inspect.signature(processor.post_process_grounded_object_detection)
    kwargs = {
        "outputs": outputs,
        "input_ids": input_ids,
        "text_threshold": text_thresh,
        "target_sizes": target_sizes,
    }
    if "threshold" in sig.parameters:
        kwargs["threshold"] = box_thresh
    else:
        kwargs["box_threshold"] = box_thresh
    return processor.post_process_grounded_object_detection(**kwargs)[0]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = prepare_local_model(MODEL_ID, LOCAL_MODEL_DIR)

    print(f"🚀 正在加载 {MODEL_NAME} ({model_path}) | device={device}")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path, local_files_only=True).to(device)
    model.eval()

    img_files = sorted([f for f in os.listdir(TEST_IMG_DIR) if f.lower().endswith((".jpg", ".png"))])
    print(f"🔍 找到 {len(img_files)} 张测试图片 | prompt='{TEXT_PROMPT}' | box_th={BOX_THRESH}, text_th={TEXT_THRESH}")
    os.makedirs(VIS_DIR, exist_ok=True)

    gt_counts, pred_counts, subsets = [], [], []
    total_tp = total_fp = total_fn = 0

    for i, file in enumerate(tqdm(img_files, desc=f"{MODEL_NAME} 推理中")):
        gt_boxes_xyxyn = load_gt_boxes_xyxyn(file)
        gt_counts.append(len(gt_boxes_xyxyn))
        subsets.append(get_agar_subset(file))

        img_path = os.path.join(TEST_IMG_DIR, file)
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        inputs = processor(images=image, text=TEXT_PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        res = post_process_compat(
            processor, outputs, inputs.input_ids,
            target_sizes=[(h, w)], box_thresh=BOX_THRESH, text_thresh=TEXT_THRESH
        )

        boxes_t = res["boxes"].detach().cpu()
        scores_t = res["scores"].detach().cpu()

        # 可选标准 NMS 去重
        if NMS_IOU is not None and len(boxes_t) > 0:
            keep = nms(boxes_t, scores_t, NMS_IOU)
            boxes_t = boxes_t[keep]
            scores_t = scores_t[keep]

        if len(boxes_t) > 0:
            pred_boxes_px = boxes_t.numpy().astype(np.float32)
            pred_confs = scores_t.numpy().astype(np.float32)
            pred_boxes_xyxyn = pred_boxes_px / np.array([w, h, w, h], dtype=np.float32)
            pred_boxes_xyxyn = np.clip(pred_boxes_xyxyn, 0.0, 1.0)
        else:
            pred_boxes_px = np.zeros((0, 4), dtype=np.float32)
            pred_boxes_xyxyn = np.zeros((0, 4), dtype=np.float32)
            pred_confs = np.zeros((0,), dtype=np.float32)

        pred_counts.append(len(pred_boxes_xyxyn))
        tp, fp, fn = match_predictions(pred_boxes_xyxyn, pred_confs, gt_boxes_xyxyn, iou_thresh=IOU_THRESH)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # 抽样可视化 (绿色=GT, 红色=Pred)
        if i < VIS_NUM:
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            for b in gt_boxes_xyxyn:
                x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for b, s in zip(pred_boxes_px, pred_confs):
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img_cv, f"{s:.2f}", (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(VIS_DIR, f"vis_{i}_{file}"), img_cv)

    m = compute_all_metrics(pred_counts, gt_counts, subsets, total_tp, total_fp, total_fn)
    sc = m["subset_counts"]
    sm = m["subset_maes"]
    total_preds = int(np.sum(pred_counts))
    total_gts = int(np.sum(gt_counts))

    print("\n" + "=" * 115)
    print(f"🏆 {MODEL_NAME} 评估结果 (prompt='{TEXT_PROMPT}', box_th={BOX_THRESH}, IoU={IOU_THRESH}) | 总预测框: {total_preds} / 总真实框: {total_gts}")
    print(f"📸 抽样可视化已保存至: ./{VIS_DIR}/ (绿色=真实框, 红色=预测框)")
    print("=" * 115)
    print(f"{'Method':<16} | {'MAE↓':<8} | {'RMSE↓':<8} | {'sMAPE(%)↓':<10} | {'R2↑':<8} | {'Prec↑':<8} | {'Rec↑':<8} | {'F1↑':<8}")
    print("-" * 115)
    print(f"{MODEL_NAME:<16} | {m['MAE']:<8.4f} | {m['RMSE']:<8.4f} | {m['sMAPE']:<10.2f} | {m['R2']:<8.4f} | {m['Precision']:<8.4f} | {m['Recall']:<8.4f} | {m['F1']:<8.4f}")
    print("-" * 115)
    print(
        f"AGAR 官方子集 MAE: "
        f"Bright(n={sc['bright']})={sm['bright']:.4f} | "
        f"Dark(n={sc['dark']})={sm['dark']:.4f} | "
        f"Vague(n={sc['vague']})={sm['vague']:.4f} | "
        f"LowRes(n={sc['lower-resolution']})={sm['lower-resolution']:.4f}"
    )
    print("=" * 115)


if __name__ == "__main__":
    main()
