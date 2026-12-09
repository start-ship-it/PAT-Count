import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BASELINE_CONF = 0.25


def logit_fn(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def add_geo_and_sem(df_box, pred_csv):
    s3_by_img = {
        k: v[["x1n", "y1n", "x2n", "y2n"]].values
        for k, v in df_box[df_box["group"] == "S3"].groupby("image")
    }
    max_s3_iou = np.zeros(len(df_box), dtype=np.float64)
    for idx, r in enumerate(df_box.itertuples(index=False)):
        if r.group != "S2":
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
            max_s3_iou[idx] = float(np.max(inter / np.maximum(a2 + a3 - inter, 1e-8)))

    df_box["max_s3_iou"] = max_s3_iou
    df_box["vis_lo"] = logit_fn(df_box["conf"].values)

    df_p = pd.read_csv(pred_csv)
    mp = dict(zip(df_p["sample_id"].values, df_p["delta"].values))
    delta = df_box["sample_id"].map(mp).fillna(0.0).values
    df_box["q_sem"] = sigmoid(delta)
    df_box["g_sem"] = (1.0 - max_s3_iou) * df_box["q_sem"].values
    return df_box


def fast_mae(df_img, df_box, keep_mask):
    counts = df_box.loc[keep_mask].groupby("image").size().to_dict()
    preds = np.array([counts.get(i, 0) for i in df_img["image"].values], dtype=np.float64)
    return float(np.mean(np.abs(preds - df_img["gt_count"].values)))


def main():
    print("=" * 85)
    print("📊 一、AGAR 数据集划分精确统计（可直接补入 Section IV-A）")
    print("=" * 85)
    total_imgs, total_gt = 0, 0
    for sp in ["train", "val", "test"]:
        fn = f"pat_a_{sp}_images.csv"
        if os.path.exists(fn):
            d = pd.read_csv(fn)
            total_imgs += len(d)
            total_gt += int(d["gt_count"].sum())
            sub_str = ", ".join([f"{k}={v}" for k, v in d["subset"].value_counts().items()])
            print(f"  [{sp.upper():<5}] 图像数={len(d):>5} | 真实菌落数={int(d['gt_count'].sum()):>7} | S2框数={int(d['s2_count'].sum()):>6} | ({sub_str})")
    print(f"  [TOTAL] 图像数={total_imgs:>5} | 真实菌落数={total_gt:>7}")

    if os.path.exists("pat_a_val_s2_meta_tagged.csv"):
        dv_tag = pd.read_csv("pat_a_val_s2_meta_tagged.csv")
        n_val_s2 = len(dv_tag)
        n_val_pure = int((dv_tag["is_pure_clean"] == 1).sum()) if "is_pure_clean" in dv_tag.columns else -1
        print(f"  [VAL S2] |V_2|={n_val_s2} | Val Pure-Artifact n={n_val_pure}")

    df_vi = pd.read_csv("pat_a_val_images.csv")
    df_vb = add_geo_and_sem(pd.read_csv("pat_a_val_boxes.csv"), "pat_a_preds_lora_triplet_val.csv")
    df_ti = pd.read_csv("pat_a_test_images.csv")
    df_tb = add_geo_and_sem(pd.read_csv("pat_a_test_boxes.csv"), "pat_a_preds_lora_triplet_test.csv")

    feat_cols = ["vis_lo", "max_s3_iou", "g_sem"]
    s2_v, s3_v = df_vb["group"].values == "S2", df_vb["group"].values == "S3"
    s2_t, s3_t = df_tb["group"].values == "S2", df_tb["group"].values == "S3"

    clf = LogisticRegression(C=1.0, solver="lbfgs").fit(
        df_vb.loc[s2_v, feat_cols].values,
        df_vb.loc[s2_v, "is_gt_tp"].values,
    )
    pv = np.zeros(len(df_vb))
    pv[s2_v] = clf.predict_proba(df_vb.loc[s2_v, feat_cols].values)[:, 1]

    best_tau, best_v_mae = 0.50, 1e9
    for tau in np.linspace(0.25, 0.75, 51):
        mae = fast_mae(df_vi, df_vb, s3_v | (s2_v & (pv >= tau)))
        if mae < best_v_mae:
            best_v_mae, best_tau = mae, float(tau)

    pt = np.zeros(len(df_tb))
    pt[s2_t] = clf.predict_proba(df_tb.loc[s2_t, feat_cols].values)[:, 1]

    keep_base = df_tb["conf"].values >= BASELINE_CONF
    keep_pat = s3_t | (s2_t & (pt >= best_tau))

    cnt_base = df_tb.loc[keep_base].groupby("image").size().to_dict()
    cnt_pat = df_tb.loc[keep_pat].groupby("image").size().to_dict()

    imgs = df_ti["image"].values
    gt = df_ti["gt_count"].values.astype(int)
    s2_cnt = df_ti["s2_count"].values.astype(int)
    pred_base = np.array([cnt_base.get(i, 0) for i in imgs], dtype=int)
    pred_pat = np.array([cnt_pat.get(i, 0) for i in imgs], dtype=int)

    ae_base = np.abs(pred_base - gt)
    ae_pat = np.abs(pred_pat - gt)

    improved = ae_pat < ae_base
    degraded = ae_pat > ae_base
    unchanged = ae_pat == ae_base

    untouched_s2_zero = (s2_cnt == 0)
    routed_same_pred = (s2_cnt > 0) & (pred_pat == pred_base)
    routed_flipped_same_ae = (s2_cnt > 0) & (pred_pat != pred_base) & (ae_pat == ae_base)
    pred_identical = (pred_pat == pred_base)

    print("\n" + "=" * 85)
    print("🔎 二、测试集平板级计数变化精确统计（与正文校准校验）")
    print("=" * 85)
    print(f"  校验 MAE: YOLO26n@0.25={ae_base.mean():.4f} -> PAT-Count={ae_pat.mean():.4f} | Val τ*={best_tau:.2f}")
    print(f"  总平板数 (|T|)            : {len(imgs)}")
    print(f"  ├─ 误差减小 (Improved)    : {improved.sum():>4} ({improved.mean()*100:5.2f}%) | 累计减少误差={int((ae_base[improved]-ae_pat[improved]).sum())}")
    print(f"  ├─ 误差不变 (Unchanged)   : {unchanged.sum():>4} ({unchanged.mean()*100:5.2f}%)")
    print(f"  │   ├─ 零调用跳过 (S2=0)  : {untouched_s2_zero.sum():>4} ({untouched_s2_zero.mean()*100:5.2f}%)")
    print(f"  │   ├─ 进入S2但计数相同   : {routed_same_pred.sum():>4} ({routed_same_pred.mean()*100:5.2f}%)")
    print(f"  │   └─ 计数变号但|误差|同 : {routed_flipped_same_ae.sum():>4} ({routed_flipped_same_ae.mean()*100:5.2f}%)")
    print(f"  └─ 误差增大 (Degraded)    : {degraded.sum():>4} ({degraded.mean()*100:5.2f}%) | 累计增加误差={int((ae_pat[degraded]-ae_base[degraded]).sum())}")
    print(f"  ★ 预测计数完全一致的平板  : {pred_identical.sum():>4} ({pred_identical.mean()*100:5.2f}%)")

    print("\n  --- 按官方子集拆解 ---")
    print(f"  {'Subset':<18} | {'N':>4} | {'Improved':>8} | {'Unchanged':>9} | {'Degraded':>8} | {'Net ΔErr':>8}")
    print("  " + "-" * 70)
    for sub in ["bright", "dark", "vague", "lower-resolution"]:
        m = df_ti["subset"].values == sub
        net_d = int((ae_pat[m] - ae_base[m]).sum())
        print(f"  {sub:<18} | {m.sum():>4} | {(improved & m).sum():>8} | {(unchanged & m).sum():>9} | {(degraded & m).sum():>8} | {net_d:>+8d}")
    print("=" * 85)


if __name__ == "__main__":
    main()
