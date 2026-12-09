import os
import re
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# ================= 配置区 =================
# 注意：跑 YOLOv11n / YOLOv12n 时请将下方权重路径替换为对应模型的 best.pt
WEIGHT_PATH = "/root/autodl-tmp/yolo26n/yolov11/weight/best_yolov11.pt"
TEST_IMG_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format/images/test"
TEST_LABEL_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format/labels/test"

MODEL_NAME = "YOLOv11n"
IMG_SIZE = 1024      # 与训练脚本保持一致
CONF_THRESH = 0.25   # 推理置信度阈值
NMS_THRESH = 0.50    # 推理 NMS IoU 阈值（统一为 0.50）
IOU_THRESH = 0.50    # Precision/Recall/F1 的 GT 匹配 IoU 阈值
# ==========================================


def get_agar_subset(filename):
    """直接复用转换脚本中的 AGAR 官方 ID 区间划分"""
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

    # 1. 全局计数指标
    mae = np.mean(abs_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    denom = (np.abs(preds) + np.abs(gt)) / 2.0
    smape = 100.0 * np.mean(np.where(denom > 0, abs_errors / denom, 0.0))
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-8)

    # 2. 检测级防抵消指标
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    # 3. AGAR 官方 4 个客观子集 MAE
    subset_maes = {}
    subset_counts = {}
    for cat in ["bright", "dark", "vague", "lower-resolution"]:
        mask = (subsets == cat)
        subset_counts[cat] = int(np.sum(mask))
        subset_maes[cat] = float(np.mean(abs_errors[mask])) if np.any(mask) else 0.0

    return {
        "MAE": mae, "RMSE": rmse, "sMAPE": smape, "R2": r2,
        "Precision": precision, "Recall": recall, "F1": f1,
        "subset_maes": subset_maes, "subset_counts": subset_counts,
    }


def main():
    print(f"🚀 正在加载模型: {WEIGHT_PATH}")
    model = YOLO(WEIGHT_PATH)

    img_files = sorted([f for f in os.listdir(TEST_IMG_DIR) if f.lower().endswith((".jpg", ".png"))])
    print(f"🔍 找到 {len(img_files)} 张测试图片，开始推理 (imgsz={IMG_SIZE}, conf={CONF_THRESH}, nms={NMS_THRESH})...")

    gt_counts, pred_counts, subsets = [], [], []
    total_tp = total_fp = total_fn = 0

    for file in tqdm(img_files, desc=f"{MODEL_NAME} 推理中"):
        gt_boxes = load_gt_boxes_xyxyn(file)
        gt_counts.append(len(gt_boxes))
        subsets.append(get_agar_subset(file))

        img_path = os.path.join(TEST_IMG_DIR, file)
        results = model.predict(
            source=img_path,
            imgsz=IMG_SIZE,
            conf=CONF_THRESH,
            iou=NMS_THRESH,
            verbose=False,
        )

        boxes_obj = results[0].boxes
        if len(boxes_obj) > 0:
            pred_boxes = boxes_obj.xyxyn.cpu().numpy()
            pred_confs = boxes_obj.conf.cpu().numpy()
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_confs = np.zeros((0,), dtype=np.float32)

        pred_counts.append(len(pred_boxes))
        tp, fp, fn = match_predictions(pred_boxes, pred_confs, gt_boxes, iou_thresh=IOU_THRESH)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    m = compute_all_metrics(pred_counts, gt_counts, subsets, total_tp, total_fp, total_fn)
    sc = m["subset_counts"]
    sm = m["subset_maes"]

    print("\n" + "=" * 115)
    print(f"🏆 {MODEL_NAME} 评估结果 (imgsz={IMG_SIZE}, conf={CONF_THRESH}, nms={NMS_THRESH}, IoU={IOU_THRESH})")
    print("=" * 115)
    print(f"{'Method':<14} | {'MAE↓':<8} | {'RMSE↓':<8} | {'sMAPE(%)↓':<10} | {'R2↑':<8} | {'Prec↑':<8} | {'Rec↑':<8} | {'F1↑':<8}")
    print("-" * 115)
    print(f"{MODEL_NAME:<14} | {m['MAE']:<8.4f} | {m['RMSE']:<8.4f} | {m['sMAPE']:<10.2f} | {m['R2']:<8.4f} | {m['Precision']:<8.4f} | {m['Recall']:<8.4f} | {m['F1']:<8.4f}")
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