import numpy as np
import pandas as pd

ALPHA_VIS, ALPHA_GEO, ALPHA_SEM, BIAS, TAU_STAR = 1.0346, -0.6332, 1.4783, -0.2610, 0.39
MS_PER_BOX = 83.36

df_img = pd.read_csv("pat_a_test_images.csv")
df_box = pd.read_csv("pat_a_test_boxes.csv")
df_pred = pd.read_csv("pat_a_preds_lora_triplet_test.csv")

delta_map = dict(zip(df_pred["sample_id"].values, df_pred["delta"].values))
df_box["delta"] = df_box["sample_id"].map(delta_map).fillna(0.0).values
p_clip = np.clip(df_box["conf"].values, 1e-4, 1.0 - 1e-4)
df_box["vis_lo"] = np.log(p_clip / (1.0 - p_clip))
df_box["p_sem"] = 1.0 / (1.0 + np.exp(-np.clip(df_box["delta"].values, -30, 30)))


def compute_max_s3_iou(df, tau_high):
    s3_by_img = {
        k: v[["x1n", "y1n", "x2n", "y2n"]].values
        for k, v in df[df["conf"] >= tau_high].groupby("image")
    }
    ious = np.zeros(len(df), dtype=np.float32)
    for idx, r in enumerate(df.itertuples()):
        if r.conf >= tau_high:
            continue
        b3 = s3_by_img.get(r.image)
        if b3 is not None and len(b3) > 0:
            ix1 = np.maximum(b3[:, 0], r.x1n)
            iy1 = np.maximum(b3[:, 1], r.y1n)
            ix2 = np.minimum(b3[:, 2], r.x2n)
            iy2 = np.minimum(b3[:, 3], r.y2n)
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            a2 = max((r.x2n - r.x1n) * (r.y2n - r.y1n), 1e-8)
            a3 = np.maximum(0.0, b3[:, 2] - b3[:, 0]) * np.maximum(0.0, b3[:, 3] - b3[:, 1])
            ious[idx] = float(np.max(inter / np.maximum(a2 + a3 - inter, 1e-8)))
    return ious


bands = [
    (0.25, 0.25),
    (0.20, 0.35),
    (0.15, 0.40),
    (0.15, 0.45),
    (0.15, 0.50),
    (0.10, 0.40),
    (0.10, 0.50),
]

gt = df_img["gt_count"].values.astype(np.float64)
n_imgs = len(df_img)

print("=" * 98)
print(f"{'Routing Band':<16} | {'S2 Boxes':<9} | {'S2 Ratio':<9} | {'Avg S2 ms/img':<14} | {'MAE↓':<8} | {'RMSE↓':<8} | {'sMAPE(%)↓':<9}")
print("-" * 98)

full_s2_cnt = int(((df_box["conf"] >= 0.10) & (df_box["conf"] < 0.50)).sum())

for low, high in bands:
    conf = df_box["conf"].values
    if low == high:
        keep = conf >= low
        n_s2 = 0
    else:
        max_iou = compute_max_s3_iou(df_box, high)
        g_sem = (1.0 - max_iou) * df_box["p_sem"].values
        score = ALPHA_VIS * df_box["vis_lo"].values + ALPHA_GEO * max_iou + ALPHA_SEM * g_sem + BIAS
        prob = 1.0 / (1.0 + np.exp(-np.clip(score, -30, 30)))
        s2_mask = (conf >= low) & (conf < high)
        n_s2 = int(s2_mask.sum())
        keep = (conf >= high) | (s2_mask & (prob >= TAU_STAR))

    counts = df_box.loc[keep].groupby("image").size().to_dict()
    preds = np.array([counts.get(im, 0) for im in df_img["image"].values], dtype=np.float64)
    err = preds - gt
    abs_err = np.abs(err)
    denom = (np.abs(preds) + np.abs(gt)) / 2.0
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(100.0 * np.mean(np.divide(abs_err, denom, out=np.zeros_like(abs_err), where=denom > 0)))
    avg_ms = (n_s2 / n_imgs) * MS_PER_BOX
    label = "YOLO26n (0.25)" if low == high else f"[{low:.2f}, {high:.2f})"
    print(f"{label:<16} | {n_s2:<9d} | {n_s2/full_s2_cnt*100:>6.1f}%   | {avg_ms:<14.2f} | {mae:<8.4f} | {rmse:<8.4f} | {smape:<9.2f}")

print("=" * 98)
