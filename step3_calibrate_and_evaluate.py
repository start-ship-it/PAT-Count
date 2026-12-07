import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon, binomtest

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.grid"] = False
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["font.size"] = 9.0
plt.rcParams["axes.labelsize"] = 9.5
plt.rcParams["xtick.labelsize"] = 8.5
plt.rcParams["ytick.labelsize"] = 8.5


def logit_fn(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def load_gt_dict(dataset_root, split_name, image_list):
    lbl_dir = os.path.join(dataset_root, "labels", split_name)
    gt_dict = {}
    for file in image_list:
        txt_path = os.path.join(lbl_dir, os.path.splitext(file)[0] + ".txt")
        boxes = []
        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cx, cy, w, h = map(float, parts[1:5])
                        boxes.append([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])
        gt_dict[file] = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
    return gt_dict


def compute_iou_matrix(boxes1, boxes2):
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-8)


def add_geo_and_pure_flags(df_box, gt_dict, pure_iou_thresh=0.05):
    s3_by_img = {
        k: v[["x1n", "y1n", "x2n", "y2n"]].values
        for k, v in df_box[df_box["group"] == "S3"].groupby("image")
    }
    max_s3_iou, is_pure_clean = [], []

    for _, r in df_box.iterrows():
        if r["group"] != "S2":
            max_s3_iou.append(0.0)
            is_pure_clean.append(0)
            continue

        b = np.array([[r["x1n"], r["y1n"], r["x2n"], r["y2n"]]], dtype=np.float32)
        a2 = max((r["x2n"] - r["x1n"]) * (r["y2n"] - r["y1n"]), 1e-8)

        b3 = s3_by_img.get(r["image"])
        if b3 is not None and len(b3) > 0:
            ix1 = np.maximum(b3[:, 0], r["x1n"])
            iy1 = np.maximum(b3[:, 1], r["y1n"])
            ix2 = np.minimum(b3[:, 2], r["x2n"])
            iy2 = np.minimum(b3[:, 3], r["y2n"])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            a3 = np.maximum(0.0, b3[:, 2] - b3[:, 0]) * np.maximum(0.0, b3[:, 3] - b3[:, 1])
            max_s3_iou.append(float(np.max(inter / np.maximum(a2 + a3 - inter, 1e-8))))
        else:
            max_s3_iou.append(0.0)

        gb = gt_dict.get(r["image"], np.zeros((0, 4), dtype=np.float32))
        max_gt_iou = float(np.max(compute_iou_matrix(b, gb))) if len(gb) > 0 else 0.0
        is_pure_clean.append(1 if (r["is_gt_tp"] == 1 or max_gt_iou < pure_iou_thresh) else 0)

    df_box["max_s3_iou"] = max_s3_iou
    df_box["is_pure_clean"] = is_pure_clean
    df_box["vis_lo"] = logit_fn(df_box["conf"].values)
    return df_box


def attach_delta_and_gate(df_box, pred_csv, prefix):
    df_p = pd.read_csv(pred_csv)
    mp = dict(zip(df_p["sample_id"].values, df_p["delta"].values))
    d = df_box["sample_id"].map(mp).fillna(0.0).values
    df_box[f"d_{prefix}"] = d
    df_box[f"p_{prefix}"] = sigmoid(d)
    df_box[f"g_{prefix}"] = (1.0 - df_box["max_s3_iou"].values) * df_box[f"p_{prefix}"].values
    return df_box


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


def evaluate_kept_boxes(df_img, df_box, keep_mask, gt_dict, iou_thresh=0.50):
    kept = df_box[keep_mask]
    grouped = {k: v for k, v in kept.groupby("image")}
    preds, gts, subsets = [], [], []
    total_tp = total_fp = total_fn = 0

    for _, row in df_img.iterrows():
        img = row["image"]
        gt_boxes = gt_dict[img]
        gts.append(len(gt_boxes))
        subsets.append(row["subset"])
        if img in grouped:
            sub = grouped[img]
            p_boxes = sub[["x1n", "y1n", "x2n", "y2n"]].values.astype(np.float32)
            p_confs = sub["conf"].values.astype(np.float32)
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float32)
            p_confs = np.zeros((0,), dtype=np.float32)
        preds.append(len(p_boxes))
        tp, fp, fn = match_predictions(p_boxes, p_confs, gt_boxes, iou_thresh=iou_thresh)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    preds = np.array(preds, dtype=np.float64)
    gts = np.array(gts, dtype=np.float64)
    subsets = np.array(subsets)
    errors = preds - gts
    abs_errors = np.abs(errors)
    denom = (np.abs(preds) + np.abs(gts)) / 2.0
    smape_arr = 100.0 * np.divide(abs_errors, denom, out=np.zeros_like(abs_errors), where=denom > 0)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    smape = float(np.mean(smape_arr))
    r2 = float(1.0 - np.sum(errors ** 2) / max(np.sum((gts - np.mean(gts)) ** 2), 1e-8))
    prec = total_tp / max(total_tp + total_fp, 1)
    rec = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)

    sub_maes = {
        cat: float(np.mean(abs_errors[subsets == cat])) if np.any(subsets == cat) else 0.0
        for cat in ["bright", "dark", "vague", "lower-resolution"]
    }
    return {
        "MAE": mae, "RMSE": rmse, "sMAPE": smape, "R2": r2,
        "Precision": prec, "Recall": rec, "F1": f1,
        "Bright": sub_maes["bright"], "Dark": sub_maes["dark"],
        "Vague": sub_maes["vague"], "LowRes": sub_maes["lower-resolution"],
        "preds": preds, "gts": gts, "ae": abs_errors, "smape_arr": smape_arr,
    }


def fast_mae(df_img, df_box, keep_mask):
    counts = df_box.loc[keep_mask].groupby("image").size().to_dict()
    preds = np.array([counts.get(i, 0) for i in df_img["image"].values], dtype=np.float64)
    return float(np.mean(np.abs(preds - df_img["gt_count"].values)))


def fit_on_val_and_predict_test(df_vi, df_vb, df_tb, feat_cols):
    s2_v, s3_v = df_vb["group"].values == "S2", df_vb["group"].values == "S3"
    s2_t, s3_t = df_tb["group"].values == "S2", df_tb["group"].values == "S3"

    X_v = df_vb.loc[s2_v, feat_cols].values
    y_v = df_vb.loc[s2_v, "is_gt_tp"].values
    X_t = df_tb.loc[s2_t, feat_cols].values

    clf = LogisticRegression(C=1.0, solver="lbfgs").fit(X_v, y_v)
    pv = np.zeros(len(df_vb))
    pv[s2_v] = clf.predict_proba(X_v)[:, 1]

    best_tau, best_v_mae = 0.50, 1e9
    for tau in np.linspace(0.25, 0.75, 51):
        mae = fast_mae(df_vi, df_vb, s3_v | (s2_v & (pv >= tau)))
        if mae < best_v_mae:
            best_v_mae, best_tau = mae, float(tau)

    pt = np.zeros(len(df_tb))
    pt[s2_t] = clf.predict_proba(X_t)[:, 1]
    keep_test = s3_t | (s2_t & (pt >= best_tau))
    test_auc = roc_auc_score(df_tb.loc[s2_t, "is_gt_tp"].values, pt[s2_t])
    return clf, best_tau, best_v_mae, test_auc, keep_test, pt[s2_t] >= best_tau


def plot_sensitivity(df_vi, df_vb, clf_full, best_tau, feat_cols, baseline_conf, output_dir):
    s2_v, s3_v = df_vb["group"].values == "S2", df_vb["group"].values == "S3"
    coefs = clf_full.coef_[0]
    bias = clf_full.intercept_[0]
    base_val_mae = fast_mae(df_vi, df_vb, df_vb["conf"].values >= baseline_conf)

    X_v = df_vb.loc[s2_v, feat_cols].values
    pv = np.zeros(len(df_vb))
    pv[s2_v] = clf_full.predict_proba(X_v)[:, 1]
    taus = np.linspace(0.20, 0.80, 31)
    mae_tau = [fast_mae(df_vi, df_vb, s3_v | (s2_v & (pv >= t))) for t in taus]

    sem_idx = feat_cols.index("g_lora_triplet")
    eta_grid = np.linspace(0.0, 2.5, 26)
    mae_eta = []
    for eta in eta_grid:
        c_mod = coefs.copy()
        c_mod[sem_idx] *= eta
        p_eta = np.zeros(len(df_vb))
        p_eta[s2_v] = sigmoid(X_v @ c_mod + bias)
        mae_eta.append(fast_mae(df_vi, df_vb, s3_v | (s2_v & (p_eta >= best_tau))))

    fig, axes = plt.subplots(2, 1, figsize=(4.5, 5.8), facecolor="white")

    axes[0].plot(taus, mae_tau, color="#1f77b4", marker="o", markersize=3.2, linewidth=1.6, label="PAT-Count (Val)")
    axes[0].axhline(base_val_mae, color="#d62728", linestyle="--", linewidth=1.2, label=f"YOLO26n ({base_val_mae:.4f})")
    axes[0].axvline(best_tau, color="#2ca02c", linestyle=":", linewidth=1.4, label=rf"Calibrated $\tau^*={best_tau:.2f}$")
    axes[0].set_xlabel(r"Decision Probability Threshold $\tau$", fontweight="bold", labelpad=3)
    axes[0].set_ylabel("Validation MAE", fontweight="bold", labelpad=4)
    axes[0].text(
        0.5, -0.26, r"(a) Sensitivity to Decision Threshold $\tau$",
        transform=axes[0].transAxes, ha="center", va="top", fontweight="bold", fontsize=9.8,
    )
    axes[0].legend(loc="best", frameon=True, edgecolor="black", facecolor="white", framealpha=0.95, fontsize=8.0)

    axes[1].plot(eta_grid, mae_eta, color="#1f77b4", marker="s", markersize=3.2, linewidth=1.6, label="PAT-Count (Val)")
    axes[1].axhline(base_val_mae, color="#d62728", linestyle="--", linewidth=1.2, label=f"YOLO26n ({base_val_mae:.4f})")
    axes[1].axvline(1.0, color="#2ca02c", linestyle=":", linewidth=1.4, label=r"Calibrated Semantic Weight ($\eta=1.0$)")
    axes[1].set_xlabel(r"Semantic Weight Multiplier $\eta$ ($\alpha_3 \to \eta \alpha_3$)", fontweight="bold", labelpad=3)
    axes[1].set_ylabel("Validation MAE", fontweight="bold", labelpad=4)
    axes[1].text(
        0.5, -0.26, r"(b) Sensitivity to Semantic Weight Scaling $\eta$",
        transform=axes[1].transAxes, ha="center", va="top", fontweight="bold", fontsize=9.8,
    )
    axes[1].legend(loc="best", frameon=True, edgecolor="black", facecolor="white", framealpha=0.95, fontsize=8.0)

    fig.tight_layout(h_pad=2.4)
    plt.savefig(os.path.join(output_dir, "val_sensitivity.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(output_dir, "val_sensitivity.svg"), bbox_inches="tight")
    plt.close()


def plot_bland_altman(gt, yolo_pred, pat_pred, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(4.5, 6.0), facecolor="white")

    ae_yolo = np.abs(yolo_pred - gt)
    ae_pat = np.abs(pat_pred - gt)
    improved = ae_pat < ae_yolo
    others = ~improved

    ax = axes[0]
    mean_y = 0.5 * (gt + yolo_pred)
    diff_y = yolo_pred - gt
    md_y, sd_y = float(np.mean(diff_y)), float(np.std(diff_y))
    hi_y, lo_y = md_y + 1.96 * sd_y, md_y - 1.96 * sd_y

    ax.scatter(mean_y, diff_y, alpha=0.32, s=12, c="#d62728", edgecolors="none", zorder=2)
    ax.axhline(md_y, color="#d62728", linewidth=1.6, label=f"Mean Bias: {md_y:+.2f}", zorder=3)
    ax.axhline(hi_y, color="#333333", linestyle="--", linewidth=1.1, label=f"+1.96 SD: {hi_y:+.2f}", zorder=3)
    ax.axhline(lo_y, color="#333333", linestyle="--", linewidth=1.1, label=f"-1.96 SD: {lo_y:+.2f}", zorder=3)
    ax.fill_between([-5, max(mean_y) * 1.05], lo_y, hi_y, color="gray", alpha=0.08, zorder=1)
    ax.set_xlim(-5, max(mean_y) * 1.03)
    ax.set_ylim(-15, 15)
    ax.set_xlabel(r"Mean Count $(\hat{N} + N) / 2$", fontweight="bold", labelpad=3)
    ax.set_ylabel(r"Counting Difference $(\hat{N} - N)$", fontweight="bold", labelpad=4)
    ax.text(
        0.5, -0.25, "(a) YOLO26n Baseline",
        transform=ax.transAxes, ha="center", va="top", fontweight="bold", fontsize=9.8,
    )
    ax.legend(
        loc="upper right", frameon=True, edgecolor="black", facecolor="white",
        framealpha=0.95, fontsize=7.8, borderpad=0.35, labelspacing=0.25,
    )

    ax = axes[1]
    mean_p = 0.5 * (gt + pat_pred)
    diff_p = pat_pred - gt
    md_p, sd_p = float(np.mean(diff_p)), float(np.std(diff_p))
    hi_p, lo_p = md_p + 1.96 * sd_p, md_p - 1.96 * sd_p

    ax.scatter(
        mean_p[others], diff_p[others],
        alpha=0.28, s=10, c="#8c8c8c", edgecolors="none",
        label=rf"Other Samples ($n={int(np.sum(others)):,}$)", zorder=2,
    )
    ax.scatter(
        mean_p[improved], diff_p[improved],
        alpha=0.90, s=24, c="#2ca02c", marker="o", edgecolors="white", linewidths=0.4,
        label=rf"Error Reduced ($n={int(np.sum(improved))}$)", zorder=5,
    )

    ax.axhline(md_p, color="#1f77b4", linewidth=1.6, label=f"Mean Bias: {md_p:+.2f}", zorder=3)
    ax.axhline(hi_p, color="#333333", linestyle="--", linewidth=1.1, label=f"+1.96 SD: {hi_p:+.2f}", zorder=3)
    ax.axhline(lo_p, color="#333333", linestyle="--", linewidth=1.1, label=f"-1.96 SD: {lo_p:+.2f}", zorder=3)
    ax.fill_between([-5, max(mean_p) * 1.05], lo_p, hi_p, color="gray", alpha=0.08, zorder=1)
    ax.set_xlim(-5, max(mean_p) * 1.03)
    ax.set_ylim(-15, 15)
    ax.set_xlabel(r"Mean Count $(\hat{N} + N) / 2$", fontweight="bold", labelpad=3)
    ax.set_ylabel(r"Counting Difference $(\hat{N} - N)$", fontweight="bold", labelpad=4)
    ax.text(
        0.5, -0.25, "(b) PAT-Count (Ours)",
        transform=ax.transAxes, ha="center", va="top", fontweight="bold", fontsize=9.8,
    )
    ax.legend(
        loc="upper right", ncol=2, columnspacing=0.8, handletextpad=0.4,
        frameon=True, edgecolor="black", facecolor="white", framealpha=0.95,
        fontsize=7.2, borderpad=0.35, labelspacing=0.25,
    )

    fig.tight_layout(h_pad=2.3)
    plt.savefig(os.path.join(output_dir, "bland_altman.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(output_dir, "bland_altman.svg"), bbox_inches="tight")
    plt.close()


def run_significance_tests(name, res_base, res_pat):
    diff_ae = res_base["ae"] - res_pat["ae"]
    nz_ae = diff_ae[diff_ae != 0]
    w_ae_p = float(wilcoxon(nz_ae).pvalue) if len(nz_ae) > 0 else 1.0

    diff_smape = res_base["smape_arr"] - res_pat["smape_arr"]
    nz_smape = diff_smape[diff_smape != 0]
    w_smape_p = float(wilcoxon(nz_smape).pvalue) if len(nz_smape) > 0 else 1.0

    wins = int(np.sum(res_pat["ae"] < res_base["ae"]))
    losses = int(np.sum(res_pat["ae"] > res_base["ae"]))
    ties = int(np.sum(res_pat["ae"] == res_base["ae"]))
    b_p = float(binomtest(wins, wins + losses, p=0.5).pvalue) if (wins + losses) > 0 else 1.0

    print(
        f"PAT-Count vs {name:<24} | Wins={wins}, Losses={losses}, Ties={ties} | "
        f"Wilcoxon AE p={w_ae_p:.3e} | Wilcoxon sMAPE p={w_smape_p:.3e} | Binomial p={b_p:.3e}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default="./data/AGAR_YOLO_Format")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--baseline_conf", type=float, default=0.25)
    parser.add_argument("--iou_thresh", type=float, default=0.50)
    parser.add_argument("--pure_iou_thresh", type=float, default=0.05)
    args = parser.parse_args()

    df_vi = pd.read_csv(os.path.join(args.output_dir, "val_images.csv"))
    df_vb = pd.read_csv(os.path.join(args.output_dir, "val_boxes.csv"))
    df_ti = pd.read_csv(os.path.join(args.output_dir, "test_images.csv"))
    df_tb = pd.read_csv(os.path.join(args.output_dir, "test_boxes.csv"))

    gt_val = load_gt_dict(args.dataset_root, "val", df_vi["image"].values)
    gt_test = load_gt_dict(args.dataset_root, "test", df_ti["image"].values)
    df_vb = add_geo_and_pure_flags(df_vb, gt_val, pure_iou_thresh=args.pure_iou_thresh)
    df_tb = add_geo_and_pure_flags(df_tb, gt_test, pure_iou_thresh=args.pure_iou_thresh)

    zs_val_p = os.path.join(args.output_dir, "preds_zs_triplet_val.csv")
    zs_tst_p = os.path.join(args.output_dir, "preds_zs_triplet_test.csv")
    sg_val_p = os.path.join(args.output_dir, "preds_lora_single_val.csv")
    sg_tst_p = os.path.join(args.output_dir, "preds_lora_single_test.csv")
    tr_val_p = os.path.join(args.output_dir, "preds_lora_triplet_val.csv")
    tr_tst_p = os.path.join(args.output_dir, "preds_lora_triplet_test.csv")

    has_zs = os.path.exists(zs_val_p) and os.path.exists(zs_tst_p)
    has_single = os.path.exists(sg_val_p) and os.path.exists(sg_tst_p)
    if has_zs:
        df_vb = attach_delta_and_gate(df_vb, zs_val_p, "zs_triplet")
        df_tb = attach_delta_and_gate(df_tb, zs_tst_p, "zs_triplet")
    if has_single:
        df_vb = attach_delta_and_gate(df_vb, sg_val_p, "lora_single")
        df_tb = attach_delta_and_gate(df_tb, sg_tst_p, "lora_single")
    df_vb = attach_delta_and_gate(df_vb, tr_val_p, "lora_triplet")
    df_tb = attach_delta_and_gate(df_tb, tr_tst_p, "lora_triplet")

    s2_v, s2_t = df_vb["group"].values == "S2", df_tb["group"].values == "S2"
    pure_v = s2_v & (df_vb["is_pure_clean"].values == 1)
    pure_t = s2_t & (df_tb["is_pure_clean"].values == 1)
    yv, yt = df_vb.loc[s2_v, "is_gt_tp"].values, df_tb.loc[s2_t, "is_gt_tp"].values
    yvp, ytp = df_vb.loc[pure_v, "is_gt_tp"].values, df_tb.loc[pure_t, "is_gt_tp"].values

    print("=" * 105)
    print(f"S2 AUROC Summary | Pure (Val n={len(yvp)}, Test n={len(ytp)}) | All-S2 (Val n={len(yv)}, Test n={len(yt)})")
    print(
        f"  YOLO26n conf           | Pure: Val={roc_auc_score(yvp, df_vb.loc[pure_v, 'vis_lo']):.4f}, "
        f"Test={roc_auc_score(ytp, df_tb.loc[pure_t, 'vis_lo']):.4f} | "
        f"All: Val={roc_auc_score(yv, df_vb.loc[s2_v, 'vis_lo']):.4f}, "
        f"Test={roc_auc_score(yt, df_tb.loc[s2_t, 'vis_lo']):.4f}"
    )
    if has_zs:
        print(
            f"  Zero-Shot Triplet      | Pure: Val={roc_auc_score(yvp, df_vb.loc[pure_v, 'd_zs_triplet']):.4f}, "
            f"Test={roc_auc_score(ytp, df_tb.loc[pure_t, 'd_zs_triplet']):.4f} | "
            f"All: Val={roc_auc_score(yv, df_vb.loc[s2_v, 'd_zs_triplet']):.4f}, "
            f"Test={roc_auc_score(yt, df_tb.loc[s2_t, 'd_zs_triplet']):.4f}"
        )
    if has_single:
        print(
            f"  Clean-LoRA Single      | Pure: Val={roc_auc_score(yvp, df_vb.loc[pure_v, 'd_lora_single']):.4f}, "
            f"Test={roc_auc_score(ytp, df_tb.loc[pure_t, 'd_lora_single']):.4f} | "
            f"All: Val={roc_auc_score(yv, df_vb.loc[s2_v, 'd_lora_single']):.4f}, "
            f"Test={roc_auc_score(yt, df_tb.loc[s2_t, 'd_lora_single']):.4f}"
        )
    print(
        f"  Clean-LoRA Triplet     | Pure: Val={roc_auc_score(yvp, df_vb.loc[pure_v, 'd_lora_triplet']):.4f}, "
        f"Test={roc_auc_score(ytp, df_tb.loc[pure_t, 'd_lora_triplet']):.4f} | "
        f"All: Val={roc_auc_score(yv, df_vb.loc[s2_v, 'd_lora_triplet']):.4f}, "
        f"Test={roc_auc_score(yt, df_tb.loc[s2_t, 'd_lora_triplet']):.4f}"
    )
    print("=" * 105)

    best_yth, best_ymae = args.baseline_conf, 1e9
    for th in np.linspace(0.10, 0.50, 41):
        mae = fast_mae(df_vi, df_vb, df_vb["conf"].values >= th)
        if mae < best_ymae:
            best_ymae, best_yth = mae, float(th)

    res_yolo_def = evaluate_kept_boxes(
        df_ti, df_tb, df_tb["conf"].values >= args.baseline_conf, gt_test, iou_thresh=args.iou_thresh
    )
    res_yolo_tuned = evaluate_kept_boxes(
        df_ti, df_tb, df_tb["conf"].values >= best_yth, gt_test, iou_thresh=args.iou_thresh
    )

    summary_rows = [
        {"Method": f"YOLO26n (conf>={args.baseline_conf:.2f})", "Tau": args.baseline_conf, "S2_AUROC": roc_auc_score(yt, df_tb.loc[s2_t, "vis_lo"]), **{k: res_yolo_def[k] for k in ["MAE", "RMSE", "sMAPE", "R2", "Precision", "Recall", "F1", "Bright", "Dark", "Vague", "LowRes"]}},
        {"Method": f"YOLO26n (Val-tuned {best_yth:.2f})", "Tau": best_yth, "S2_AUROC": roc_auc_score(yt, df_tb.loc[s2_t, "vis_lo"]), **{k: res_yolo_tuned[k] for k in ["MAE", "RMSE", "sMAPE", "R2", "Precision", "Recall", "F1", "Bright", "Dark", "Vague", "LowRes"]}},
    ]

    configs = [("Geo-Only Calibration", ["vis_lo", "max_s3_iou"])]
    if has_zs:
        configs.append(("Zero-Shot Triplet + Gate", ["vis_lo", "max_s3_iou", "g_zs_triplet"]))
    if has_single:
        configs.append(("Clean-LoRA Single + Gate", ["vis_lo", "max_s3_iou", "g_lora_single"]))
    configs.append(("Clean-LoRA Triplet (No Gate)", ["vis_lo", "max_s3_iou", "p_lora_triplet"]))
    configs.append(("PAT-Count (Full)", ["vis_lo", "max_s3_iou", "g_lora_triplet"]))

    clf_full = None
    best_tau_full = 0.50
    res_pat_full = None
    full_feats = ["vis_lo", "max_s3_iou", "g_lora_triplet"]

    for name, feats in configs:
        clf, tau, _, test_auc, keep_test, _ = fit_on_val_and_predict_test(df_vi, df_vb, df_tb, feats)
        res = evaluate_kept_boxes(df_ti, df_tb, keep_test, gt_test, iou_thresh=args.iou_thresh)
        summary_rows.append({
            "Method": name, "Tau": tau, "S2_AUROC": test_auc,
            **{k: res[k] for k in ["MAE", "RMSE", "sMAPE", "R2", "Precision", "Recall", "F1", "Bright", "Dark", "Vague", "LowRes"]},
        })
        if name == "PAT-Count (Full)":
            clf_full = clf
            best_tau_full = tau
            res_pat_full = res

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(args.output_dir, "eval_summary.csv"), index=False)
    print("\nTest Set Ablation Summary:")
    print(df_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(
        f"\nCalibrated PAT-Count Weights: intercept={clf_full.intercept_[0]:.4f}, "
        f"coefs={np.round(clf_full.coef_[0], 4).tolist()}, tau*={best_tau_full:.2f}"
    )

    print("\nPaired Significance Tests on Test Set:")
    run_significance_tests(f"YOLO26n (conf>={args.baseline_conf:.2f})", res_yolo_def, res_pat_full)
    run_significance_tests(f"YOLO26n (tuned {best_yth:.2f})", res_yolo_tuned, res_pat_full)

    plot_sensitivity(df_vi, df_vb, clf_full, best_tau_full, full_feats, args.baseline_conf, args.output_dir)
    plot_bland_altman(res_pat_full["gts"], res_yolo_def["preds"], res_pat_full["preds"], args.output_dir)
    print(f"\nSaved summary and figures to {args.output_dir}")


if __name__ == "__main__":
    main()
