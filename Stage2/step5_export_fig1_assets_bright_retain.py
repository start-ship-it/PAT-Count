import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DATASET_ROOT = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format"
OUT_DIR = "./fig1_assets_retain"

TOP_K = 12
SKIP_N = 0

ALPHA_VIS, ALPHA_GEO, ALPHA_SEM, BIAS, TAU_STAR = 1.0346, -0.6332, 1.4783, -0.2610, 0.39
BASELINE_CONF = 0.25

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman"]
plt.rcParams["mathtext.fontset"] = "stix"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def logit_fn(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def compute_max_s3_iou(df_box):
    s3_by_img = {
        k: v[["x1n", "y1n", "x2n", "y2n"]].values
        for k, v in df_box[df_box["group"] == "S3"].groupby("image")
    }
    ious = np.zeros(len(df_box), dtype=np.float32)
    for idx, r in enumerate(df_box.itertuples()):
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
            ious[idx] = float(np.max(inter / np.maximum(a2 + a3 - inter, 1e-8)))
    return ious


def draw_plate_with_boxes(img_bgr, df_img_boxes, target_sid):
    vis = img_bgr.copy()
    H, W = vis.shape[:2]
    thick_base = max(2, int(round(min(H, W) / 320)))

    for r in df_img_boxes[df_img_boxes["group"] == "S3"].itertuples():
        cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 200, 0), thick_base)

    for r in df_img_boxes[(df_img_boxes["group"] == "S2") & (df_img_boxes["sample_id"] != target_sid)].itertuples():
        cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 165, 255), thick_base)

    tgt = df_img_boxes[df_img_boxes["sample_id"] == target_sid].iloc[0]
    pad = max(4, thick_base * 2)
    x1, y1 = max(0, int(tgt["x1"]) - pad), max(0, int(tgt["y1"]) - pad)
    x2, y2 = min(W - 1, int(tgt["x2"]) + pad), min(H - 1, int(tgt["y2"]) + pad)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 240), thick_base * 2 + 1)
    return vis


def plot_logit_to_sigmoid(lA, lB, delta, q_prob, save_prefix):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.35), gridspec_kw={"width_ratios": [1.15, 1.0]}, facecolor="white"
    )

    labels = [r"$\ell_i^A$ (Artifact)", r"$\ell_i^B$ (Colony)"]
    vals = [lA, lB]
    colors = ["#d9534f", "#4cae4c"]
    bars = ax1.barh(labels, vals, height=0.52, color=colors, edgecolor="#333333", linewidth=0.8)
    ax1.axvline(0, color="#555555", linewidth=0.9)

    v_min, v_max = min(vals + [0.0]), max(vals + [0.0])
    span = max(v_max - v_min, 5.0)
    ax1.set_xlim(v_min - 0.18 * span, v_max + 0.28 * span)
    for bar, v in zip(bars, vals):
        ha = "left" if v >= 0 else "right"
        offset = 0.04 * span if v >= 0 else -0.04 * span
        ax1.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                 va="center", ha=ha, fontsize=9.5, fontweight="bold", color="#222222")

    ax1.set_xlabel("Single-Step Pre-Softmax Logits", fontsize=9.5)
    ax1.set_title(r"(1) Vocabulary Logits ($\Delta\ell_i = \ell_i^B - \ell_i^A$)", fontsize=9.8, fontweight="bold", pad=6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="both", labelsize=9)

    x_lim = max(6.5, abs(delta) + 2.0)
    xs = np.linspace(-x_lim, x_lim, 300)
    ys = sigmoid(xs)

    ax2.plot(xs, ys, color="#2b5c8f", linewidth=2.0, zorder=2)
    ax2.axhline(0.5, color="#bbbbbb", linestyle=":", linewidth=0.9, zorder=1)
    ax2.axvline(0.0, color="#bbbbbb", linestyle=":", linewidth=0.9, zorder=1)

    pt_color = "#2ca02c"
    ax2.plot([delta, delta], [0, q_prob], color=pt_color, linestyle="--", linewidth=1.1, zorder=3)
    ax2.plot([-x_lim, delta], [q_prob, q_prob], color=pt_color, linestyle="--", linewidth=1.1, zorder=3)
    ax2.scatter([delta], [q_prob], color=pt_color, s=55, edgecolor="white", linewidth=1.0, zorder=5)

    text_x = delta - 0.42 * x_lim if delta > 0 else delta + 0.10 * x_lim
    text_y = max(0.12, q_prob - 0.26)
    ax2.annotate(
        rf"$\Delta\ell_i={delta:+.2f}$" + "\n" + rf"$q_i={q_prob:.3f}$",
        xy=(delta, q_prob), xytext=(text_x, text_y),
        fontsize=8.8, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec=pt_color, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=pt_color, lw=1.0),
    )

    ax2.set_xlim(-x_lim, x_lim)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel(r"Logit Margin $\Delta\ell_i$", fontsize=9.5)
    ax2.set_ylabel(r"Semantic Prob. $q_i$", fontsize=9.5)
    ax2.set_title(r"(2) Sigmoid Mapping $q_i = \sigma(\Delta\ell_i)$", fontsize=9.8, fontweight="bold", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="both", labelsize=9)

    plt.tight_layout(w_pad=1.6)
    for ext in ["pdf", "svg", "png"]:
        plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


def plot_decision_gauge(conf, u_iou, q_prob, p_joint, save_prefix):
    fig, ax = plt.subplots(figsize=(4.4, 1.55), facecolor="white")

    ax.add_patch(patches.FancyBboxPatch((0.0, 0.35), TAU_STAR, 0.32, boxstyle="round,pad=0.01",
                                        fc="#fdecea", ec="#e6b0aa", lw=0.8))
    ax.add_patch(patches.FancyBboxPatch((TAU_STAR, 0.35), 1.0 - TAU_STAR, 0.32, boxstyle="round,pad=0.01",
                                        fc="#eafaf1", ec="#a9dfbf", lw=0.8))

    bar_col = "#2ca02c"
    ax.barh([0.51], [p_joint], height=0.20, color=bar_col, alpha=0.88, zorder=3)

    ax.axvline(TAU_STAR, ymin=0.18, ymax=0.88, color="#222222", linestyle="--", linewidth=1.4, zorder=4)
    ax.text(TAU_STAR, 0.90, rf"$\tau^*={TAU_STAR:.2f}$", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax.scatter([p_joint], [0.51], color=bar_col, s=60, edgecolor="white", linewidth=1.0, zorder=5)
    ax.text(0.5, 0.08,
            rf"$c_i={conf:.2f},\; u_i={u_iou:.2f},\; q_i={q_prob:.2f} \;\Rightarrow\; P_i={p_joint:.3f}$  [RETAIN (Colony)]",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=bar_col)

    ax.text(TAU_STAR * 0.5, 0.72, "Reject", ha="center", va="bottom", fontsize=8, color="#a93226")
    ax.text(TAU_STAR + (1 - TAU_STAR) * 0.5, 0.72, "Retain", ha="center", va="bottom", fontsize=8, color="#1e8449")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=8.5)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    for ext in ["pdf", "svg", "png"]:
        plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


def export_case(row, df_box, df_meta_map, case_dir):
    os.makedirs(case_dir, exist_ok=True)
    sid = int(row["sample_id"])
    img_name = row["image"]
    img_path = os.path.join(DATASET_ROOT, "images", "test", img_name)
    img_bgr = cv2.imread(img_path)

    cv2.imwrite(os.path.join(case_dir, "01_plate_raw.png"), img_bgr)
    df_img_boxes = df_box[df_box["image"] == img_name]
    vis_plate = draw_plate_with_boxes(img_bgr, df_img_boxes, sid)
    cv2.imwrite(os.path.join(case_dir, "02_plate_detected.png"), vis_plate)

    meta = df_meta_map[sid]
    for src_key, dst_name in [("pos_path", "03_triplet_pos.png"),
                              ("neg_path", "04_triplet_neg.png"),
                              ("qry_path", "05_triplet_qry.png")]:
        crop_img = cv2.imread(meta[src_key])
        if crop_img is not None:
            cv2.imwrite(os.path.join(case_dir, dst_name), crop_img)

    plot_logit_to_sigmoid(
        row["logit_A"], row["logit_B"], row["delta"], row["q_prob"],
        os.path.join(case_dir, "06_logit_to_sigmoid")
    )

    plot_decision_gauge(
        row["conf"], row["u_iou"], row["q_prob"], row["p_joint"],
        os.path.join(case_dir, "07_decision_gauge")
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df_img = pd.read_csv("pat_a_test_images.csv")
    df_box = pd.read_csv("pat_a_test_boxes.csv")
    df_meta = pd.read_csv("pat_a_test_s2_meta.csv")
    df_pred = pd.read_csv("pat_a_preds_lora_triplet_test.csv")

    df_box["u_iou"] = compute_max_s3_iou(df_box)
    s2 = df_box[df_box["group"] == "S2"].merge(
        df_pred[["sample_id", "logit_A", "logit_B", "delta"]], on="sample_id", how="inner"
    ).merge(
        df_img[["image", "gt_count", "s3_count", "s2_count"]], on="image", how="left"
    )

    s2["vis_lo"] = logit_fn(s2["conf"].values)
    s2["q_prob"] = sigmoid(s2["delta"].values)
    s2["g_sem"] = (1.0 - s2["u_iou"].values) * s2["q_prob"].values
    s2["score"] = ALPHA_VIS * s2["vis_lo"] + ALPHA_GEO * s2["u_iou"] + ALPHA_SEM * s2["g_sem"] + BIAS
    s2["p_joint"] = sigmoid(s2["score"].values)

    df_meta_map = df_meta.set_index("sample_id").to_dict(orient="index")

    base_retain = s2[
        (s2["is_gt_tp"] == 1) &
        (s2["p_joint"] >= TAU_STAR) &
        (s2["u_iou"] < 0.01) &
        (s2["s3_count"] >= 1)
    ].copy()

    base_retain["is_rescued"] = (base_retain["conf"] < BASELINE_CONF).astype(int)
    base_retain["is_hd"] = base_retain["subset"].isin(["bright", "dark"]).astype(int)

    selected = (
        base_retain
        .sort_values(by=["is_rescued", "is_hd", "delta"], ascending=[False, False, False])
        .drop_duplicates("image")
        .iloc[SKIP_N:SKIP_N + TOP_K]
    )

    print(
        f"🔎 全测试集满足 RETAIN 的独立真菌落总计 {len(base_retain)} 个 "
        f"(其中 YOLO 漏检找回 {int(base_retain['is_rescued'].sum())} 个)\n"
        f"📦 本次导出 Top-{len(selected)} 至 {OUT_DIR}/\n"
    )

    for rank, (_, r) in enumerate(selected.iterrows(), 1):
        kind = "rescued" if r["is_rescued"] == 1 else "confirmed"
        cdir = os.path.join(OUT_DIR, f"retain_{kind}_rank{rank}_{os.path.splitext(r['image'])[0]}_sid{int(r['sample_id'])}")
        export_case(r, df_box, df_meta_map, cdir)
        print(
            f"  [Rank {rank} | {kind.upper():<9}] img={r['image']} ({r['subset']}) | S3={int(r['s3_count'])} | "
            f"conf={r['conf']:.3f} | lA={r['logit_A']:.2f}, lB={r['logit_B']:.2f}, Δl={r['delta']:+.2f} "
            f"-> q_i={r['q_prob']:.3f} -> P_i={r['p_joint']:.3f} | 导出至: {cdir}"
        )
    print("\n✅ RETAIN 样本导出完毕！")


if __name__ == "__main__":
    main()
