import os
import re
import time
import argparse
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO


def get_agar_subset(filename):
    match = re.search(r"(\d+)", filename)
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


def load_gt_boxes_xyxyn(label_dir, filename):
    txt_path = os.path.join(label_dir, os.path.splitext(filename)[0] + ".txt")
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


def label_proposals_against_gt(pred_boxes_xyxyn, pred_confs, gt_boxes_xyxyn, iou_thresh=0.5):
    n_pred = len(pred_boxes_xyxyn)
    labels = np.zeros(n_pred, dtype=np.int32)
    max_ious = np.zeros(n_pred, dtype=np.float32)
    if n_pred == 0 or len(gt_boxes_xyxyn) == 0:
        return labels, max_ious
    order = np.argsort(-pred_confs)
    iou_mat = compute_iou_matrix(pred_boxes_xyxyn, gt_boxes_xyxyn)
    max_ious = np.max(iou_mat, axis=1).astype(np.float32)
    matched_gt = set()
    for idx in order:
        best_j = int(np.argmax(iou_mat[idx]))
        if iou_mat[idx, best_j] >= iou_thresh and best_j not in matched_gt:
            labels[idx] = 1
            matched_gt.add(best_j)
    return labels, max_ious


def crop_scale_aligned_bgr(img, target_box, color_bgr, neighbor_boxes=None, pad_mult=1.8, out_size=(224, 224)):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(float, target_box)
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(max(bw, bh) * pad_mult, 44.0)

    wx1, wy1 = max(0, int(round(cx - half))), max(0, int(round(cy - half)))
    wx2, wy2 = min(W, int(round(cx + half))), min(H, int(round(cy + half)))
    sub = img[wy1:wy2, wx1:wx2].copy()
    if sub.size == 0:
        return np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)

    sh, sw = sub.shape[:2]
    sub = cv2.resize(sub, out_size, interpolation=cv2.INTER_CUBIC)
    sx, sy = out_size[0] / max(sw, 1), out_size[1] / max(sh, 1)

    if neighbor_boxes is not None and len(neighbor_boxes) > 0:
        for b in neighbor_boxes:
            if b[2] < wx1 or b[0] > wx2 or b[3] < wy1 or b[1] > wy2:
                continue
            gx1 = max(0, int(round((b[0] - wx1) * sx)) - 2)
            gy1 = max(0, int(round((b[1] - wy1) * sy)) - 2)
            gx2 = min(out_size[0] - 1, int(round((b[2] - wx1) * sx)) + 2)
            gy2 = min(out_size[1] - 1, int(round((b[3] - wy1) * sy)) + 2)
            cv2.rectangle(sub, (gx1, gy1), (gx2, gy2), (0, 210, 0), 1)

    tx1 = max(0, int(round((x1 - wx1) * sx)) - 4)
    ty1 = max(0, int(round((y1 - wy1) * sy)) - 4)
    tx2 = min(out_size[0] - 1, int(round((x2 - wx1) * sx)) + 4)
    ty2 = min(out_size[1] - 1, int(round((y2 - wy1) * sy)) + 4)
    cv2.rectangle(sub, (tx1, ty1), (tx2, ty2), color_bgr, 2)
    return sub


def sample_neg_box(img_shape, q_box, all_boxes):
    H, W = img_shape[:2]
    qx1, qy1, qx2, qy2 = q_box
    qcx, qcy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
    qw, qh = max(16.0, qx2 - qx1), max(16.0, qy2 - qy1)
    step = max(qw, qh) * 1.5
    mx1, mx2, my1, my2 = W * 0.12, W * 0.88, H * 0.12, H * 0.88
    for mult in [1.5, 2.5, 4.0, 6.0, 9.0]:
        for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            rx1 = qcx + mult * step * np.cos(ang) - qw / 2
            ry1 = qcy + mult * step * np.sin(ang) - qh / 2
            rx2, ry2 = rx1 + qw, ry1 + qh
            if rx1 < mx1 or ry1 < my1 or rx2 > mx2 or ry2 > my2:
                continue
            if len(all_boxes) == 0:
                return np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
            ix1 = np.maximum(all_boxes[:, 0], rx1 - qw * 0.5)
            iy1 = np.maximum(all_boxes[:, 1], ry1 - qh * 0.5)
            ix2 = np.minimum(all_boxes[:, 2], rx2 + qw * 0.5)
            iy2 = np.minimum(all_boxes[:, 3], ry2 + qh * 0.5)
            if np.all(np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1) == 0):
                return np.array([rx1, ry1, rx2, ry2], dtype=np.float32)
    return np.array([W * 0.5 - qw / 2, H * 0.5 - qh / 2, W * 0.5 + qw / 2, H * 0.5 + qh / 2], dtype=np.float32)


def init_global_pos_fallback(dataset_root):
    img_dir = os.path.join(dataset_root, "images", "train")
    lbl_dir = os.path.join(dataset_root, "labels", "train")
    for f in sorted(os.listdir(img_dir)):
        if not f.lower().endswith((".jpg", ".png")):
            continue
        gt = load_gt_boxes_xyxyn(lbl_dir, f)
        if len(gt) > 0:
            img = cv2.imread(os.path.join(img_dir, f))
            if img is not None:
                h, w = img.shape[:2]
                return crop_scale_aligned_bgr(img, gt[0] * np.array([w, h, w, h]), (0, 210, 0))
    return np.full((224, 224, 3), 128, dtype=np.uint8)


def process_split(
    detector,
    dataset_root,
    output_dir,
    split_name,
    tau_low,
    tau_high,
    fallback_pos_bgr,
    imgsz=1024,
    nms_iou=0.50,
    iou_match_thresh=0.50,
    pure_iou_thresh=0.05,
    max_s2_samples=None,
    seed=42,
):
    img_dir = os.path.join(dataset_root, "images", split_name)
    lbl_dir = os.path.join(dataset_root, "labels", split_name)
    out_crop_dir = os.path.join(output_dir, "crops", split_name)
    os.makedirs(out_crop_dir, exist_ok=True)

    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))])

    img_records = []
    box_records = []
    stage1_times = []

    for file in tqdm(img_files, desc=f"YOLO26n [{split_name}]"):
        img_path = os.path.join(img_dir, file)
        subset = get_agar_subset(file)
        gt_boxes = load_gt_boxes_xyxyn(lbl_dir, file)

        t0 = time.perf_counter()
        res = detector.predict(source=img_path, imgsz=imgsz, conf=tau_low, iou=nms_iou, verbose=False)[0]
        s1_ms = (time.perf_counter() - t0) * 1000.0
        stage1_times.append(s1_ms)

        boxes_obj = res.boxes
        if len(boxes_obj) == 0:
            img_records.append({
                "image": file, "subset": subset, "gt_count": len(gt_boxes),
                "s3_count": 0, "s2_count": 0, "stage1_ms": s1_ms,
            })
            continue

        xyxyn = boxes_obj.xyxyn.cpu().numpy().astype(np.float32)
        xyxy = boxes_obj.xyxy.cpu().numpy().astype(np.float32)
        confs = boxes_obj.conf.cpu().numpy().astype(np.float32)
        tp_flags, max_gt_ious = label_proposals_against_gt(xyxyn, confs, gt_boxes, iou_thresh=iou_match_thresh)

        s3_mask = confs >= tau_high
        s2_mask = (confs >= tau_low) & (confs < tau_high)

        img_records.append({
            "image": file, "subset": subset, "gt_count": len(gt_boxes),
            "s3_count": int(s3_mask.sum()), "s2_count": int(s2_mask.sum()), "stage1_ms": s1_ms,
        })

        for i in range(len(confs)):
            grp = "S3" if s3_mask[i] else "S2"
            is_pure = int(tp_flags[i] == 1 or max_gt_ious[i] < pure_iou_thresh) if grp == "S2" else 0
            box_records.append({
                "image": file, "subset": subset, "group": grp,
                "x1n": xyxyn[i, 0], "y1n": xyxyn[i, 1], "x2n": xyxyn[i, 2], "y2n": xyxyn[i, 3],
                "x1": xyxy[i, 0], "y1": xyxy[i, 1], "x2": xyxy[i, 2], "y2": xyxy[i, 3],
                "conf": float(confs[i]), "is_gt_tp": int(tp_flags[i]),
                "max_gt_iou": float(max_gt_ious[i]), "is_pure_clean": is_pure,
                "sample_id": -1,
            })

    df_img = pd.DataFrame(img_records)
    df_box = pd.DataFrame(box_records)

    s2_df = df_box[df_box["group"] == "S2"].copy()
    if max_s2_samples is not None and len(s2_df) > max_s2_samples:
        rng = np.random.RandomState(seed)
        tp_idx = s2_df[s2_df["is_gt_tp"] == 1].index.values
        fp_idx = s2_df[s2_df["is_gt_tp"] == 0].index.values
        n_tp = min(len(tp_idx), max_s2_samples // 2)
        n_fp = min(len(fp_idx), max_s2_samples - n_tp)
        if n_tp + n_fp < max_s2_samples:
            extra_tp = min(len(tp_idx) - n_tp, max_s2_samples - n_tp - n_fp)
            n_tp += extra_tp
        sel_tp = rng.choice(tp_idx, size=n_tp, replace=False) if n_tp > 0 else np.array([], dtype=int)
        sel_fp = rng.choice(fp_idx, size=n_fp, replace=False) if n_fp > 0 else np.array([], dtype=int)
        selected_indices = set(np.concatenate([sel_tp, sel_fp]).tolist())
    else:
        selected_indices = set(s2_df.index.tolist())

    s3_by_img = {k: v[["x1", "y1", "x2", "y2"]].values for k, v in df_box[df_box["group"] == "S3"].groupby("image")}
    all_by_img = {k: v[["x1", "y1", "x2", "y2"]].values for k, v in df_box.groupby("image")}

    sel_df = df_box.loc[sorted(selected_indices)]
    sample_id_counter = 0
    s2_meta_rows = []

    for fname, grp in tqdm(sel_df.groupby("image"), desc=f"Cropping [{split_name}]"):
        img_bgr = cv2.imread(os.path.join(img_dir, fname))
        if img_bgr is None:
            continue
        s3_px = s3_by_img.get(fname, np.zeros((0, 4), dtype=np.float32))
        all_px = all_by_img[fname]

        for row_idx, row in grp.iterrows():
            sid = sample_id_counter
            sample_id_counter += 1
            df_box.at[row_idx, "sample_id"] = sid

            q_px = np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=np.float32)
            q_bgr = crop_scale_aligned_bgr(img_bgr, q_px, (0, 0, 255), neighbor_boxes=s3_px, pad_mult=1.8)

            pos_bgr = fallback_pos_bgr
            if len(s3_px) > 0:
                ix1, iy1 = np.maximum(s3_px[:, 0], q_px[0]), np.maximum(s3_px[:, 1], q_px[1])
                ix2, iy2 = np.minimum(s3_px[:, 2], q_px[2]), np.minimum(s3_px[:, 3], q_px[3])
                disjoint = np.where(np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1) == 0)[0]
                if len(disjoint) > 0:
                    q_c = np.array([0.5 * (q_px[0] + q_px[2]), 0.5 * (q_px[1] + q_px[3])])
                    s3_c = np.column_stack([
                        0.5 * (s3_px[disjoint, 0] + s3_px[disjoint, 2]),
                        0.5 * (s3_px[disjoint, 1] + s3_px[disjoint, 3]),
                    ])
                    best_k = disjoint[int(np.argmin(np.linalg.norm(s3_c - q_c, axis=1)))]
                    pos_bgr = crop_scale_aligned_bgr(img_bgr, s3_px[best_k], (0, 210, 0), pad_mult=1.8)

            neg_box = sample_neg_box(img_bgr.shape, q_px, all_px)
            neg_bgr = crop_scale_aligned_bgr(img_bgr, neg_box, (220, 140, 0), pad_mult=1.8)

            p_pos = os.path.join(out_crop_dir, f"{sid:06d}_pos.jpg")
            p_neg = os.path.join(out_crop_dir, f"{sid:06d}_neg.jpg")
            p_qry = os.path.join(out_crop_dir, f"{sid:06d}_qry.jpg")
            cv2.imwrite(p_pos, pos_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(p_neg, neg_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(p_qry, q_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            s2_meta_rows.append({
                "sample_id": sid, "image": fname, "subset": row["subset"],
                "conf": row["conf"], "is_gt_tp": int(row["is_gt_tp"]),
                "is_pure_clean": int(row["is_pure_clean"]),
                "pos_path": p_pos, "neg_path": p_neg, "qry_path": p_qry,
            })

    df_s2_meta = pd.DataFrame(s2_meta_rows)
    df_img.to_csv(os.path.join(output_dir, f"{split_name}_images.csv"), index=False)
    df_box.to_csv(os.path.join(output_dir, f"{split_name}_boxes.csv"), index=False)
    df_s2_meta.to_csv(os.path.join(output_dir, f"{split_name}_s2_meta.csv"), index=False)

    if split_name == "train":
        df_s2_clean = df_s2_meta[df_s2_meta["is_pure_clean"] == 1].reset_index(drop=True)
        df_s2_clean.to_csv(os.path.join(output_dir, "train_s2_clean.csv"), index=False)

    tp_rate = df_s2_meta["is_gt_tp"].mean() * 100 if len(df_s2_meta) else 0.0
    print(
        f"[{split_name.upper():<5}] Images={len(df_img)} | S3={(df_box['group'] == 'S3').sum()} | "
        f"S2 Total={(df_box['group'] == 'S2').sum()} | Saved S2={len(df_s2_meta)} (TP={tp_rate:.1f}%) | "
        f"Stage-1={np.mean(stage1_times):.2f} ms/img"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="./data/AGAR_YOLO_Format")
    parser.add_argument("--yolo_weights", type=str, default="./weights/yolo26n_best.pt")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--nms_iou", type=float, default=0.50)
    parser.add_argument("--iou_match_thresh", type=float, default=0.50)
    parser.add_argument("--pure_iou_thresh", type=float, default=0.05)
    parser.add_argument("--eval_tau_low", type=float, default=0.10)
    parser.add_argument("--eval_tau_high", type=float, default=0.50)
    parser.add_argument("--train_tau_low", type=float, default=0.08)
    parser.add_argument("--train_tau_high", type=float, default=0.55)
    parser.add_argument("--max_train_samples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    detector = YOLO(args.yolo_weights)
    fallback_pos = init_global_pos_fallback(args.dataset_root)

    process_split(
        detector, args.dataset_root, args.output_dir, "train",
        args.train_tau_low, args.train_tau_high, fallback_pos,
        imgsz=args.imgsz, nms_iou=args.nms_iou, iou_match_thresh=args.iou_match_thresh,
        pure_iou_thresh=args.pure_iou_thresh, max_s2_samples=args.max_train_samples, seed=args.seed,
    )
    process_split(
        detector, args.dataset_root, args.output_dir, "val",
        args.eval_tau_low, args.eval_tau_high, fallback_pos,
        imgsz=args.imgsz, nms_iou=args.nms_iou, iou_match_thresh=args.iou_match_thresh,
        pure_iou_thresh=args.pure_iou_thresh, max_s2_samples=None, seed=args.seed,
    )
    process_split(
        detector, args.dataset_root, args.output_dir, "test",
        args.eval_tau_low, args.eval_tau_high, fallback_pos,
        imgsz=args.imgsz, nms_iou=args.nms_iou, iou_match_thresh=args.iou_match_thresh,
        pure_iou_thresh=args.pure_iou_thresh, max_s2_samples=None, seed=args.seed,
    )


if __name__ == "__main__":
    main()
