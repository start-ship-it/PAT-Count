import os
import time
import math
import types
import random
import inspect
import argparse
from collections import deque
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

try:
    from transformers import AutoModelForImageTextToText as AutoVLMModel
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLMModel

PROMPT_SINGLE = (
    "You are auditing a candidate microbial colony detection on an agar petri dish.\n"
    "The RED box marks the candidate region; any GREEN boxes mark neighboring confirmed colonies.\n"
    "Determine whether the object inside the RED box is a genuine biological colony:\n"
    "A. Artifact / Non-colony (0): printed black dot-matrix text/digits, petri dish wall/rim glare, "
    "bubble, scratch, dry debris, or empty agar.\n"
    "B. Real colony (1): a distinct genuine microbial colony (including small, faint, or translucent colonies).\n"
    "Output only a single letter (A or B):"
)

PROMPT_TRIPLET = (
    "All three images are captured at the SAME magnification from the SAME petri dish:\n"
    "- Image 1 (GREEN box): a confirmed real microbial colony on this agar.\n"
    "- Image 2 (BLUE box): pure colony-free agar background.\n"
    "- Image 3 (RED box): the candidate region to verify (any GREEN boxes are neighboring already-counted colonies).\n\n"
    "Compare the morphology, contrast, and texture inside the RED box (Image 3) against Image 1 and Image 2:\n"
    "A. Artifact / Non-colony (0): matches agar background, printed black text/digits, dish rim reflection, "
    "scratch, or dry debris.\n"
    "B. Real colony (1): a distinct genuine microbial colony (even if smaller or fainter than Image 1).\n"
    "Output only a single letter (A or B):"
)


def patch_fast_conv3d(model):
    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv3d) and mod.padding == (0, 0, 0) and mod.groups == 1:
            def _fast_conv3d(this, x):
                if x.ndim == 5 and tuple(x.shape[2:]) == tuple(this.kernel_size):
                    w = this.weight.reshape(this.out_channels, -1)
                    return F.linear(x.reshape(x.shape[0], -1), w, this.bias).view(
                        x.shape[0], this.out_channels, 1, 1, 1
                    )
                return F.conv3d(x, this.weight, this.bias, this.stride, this.padding, this.dilation, this.groups)
            mod.forward = types.MethodType(_fast_conv3d, mod)


def apply_d4(pil_img, k, flip):
    if k == 1:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_90)
    elif k == 2:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_180)
    elif k == 3:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_270)
    if flip:
        pil_img = pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return pil_img


class S2CropDataset(Dataset):
    def __init__(self, meta_csv, mode, augment=False):
        self.df = pd.read_csv(meta_csv).reset_index(drop=True)
        self.mode = mode
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        q_img = Image.open(r["qry_path"]).convert("RGB")
        if self.mode == "triplet":
            p_img = Image.open(r["pos_path"]).convert("RGB")
            n_img = Image.open(r["neg_path"]).convert("RGB")
            imgs = [p_img, n_img, q_img]
        else:
            imgs = [q_img]
        if self.augment:
            k = random.randint(0, 3)
            flip = random.random() < 0.5
            imgs = [apply_d4(im, k, flip) for im in imgs]
        return {
            "sample_id": int(r["sample_id"]),
            "images": imgs,
            "label": int(r["is_gt_tp"]),
            "is_pure_clean": int(r["is_pure_clean"]) if "is_pure_clean" in r else 1,
        }


def make_collate_fn(processor, template_text):
    def collate_fn(batch):
        texts = [template_text] * len(batch)
        flat_imgs = [im for item in batch for im in item["images"]]
        inputs = processor(text=texts, images=flat_imgs, padding=True, return_tensors="pt")
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        sids = [item["sample_id"] for item in batch]
        pure_flags = [item["is_pure_clean"] for item in batch]
        return inputs, labels, sids, pure_flags
    return collate_fn


def build_template(processor, mode):
    if mode == "single":
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_SINGLE}]}]
    else:
        msg = [{"role": "user", "content": [
            {"type": "text", "text": "Image 1 (REF: Confirmed Colony):"}, {"type": "image"},
            {"type": "text", "text": "Image 2 (REF: Pure Agar Background):"}, {"type": "image"},
            {"type": "text", "text": "Image 3 (TARGET QUERY):"}, {"type": "image"},
            {"type": "text", "text": PROMPT_TRIPLET},
        ]}]
    return processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def evaluate_loader(model, loader, id_A, id_B, keep_last_kw, device, desc="Evaluating"):
    model.eval()
    all_sids, all_lA, all_lB, all_y, all_pure = [], [], [], [], []
    total_ms = 0.0
    n_samples = 0

    for inputs, labels, sids, pure_flags in tqdm(loader, desc=desc, leave=False):
        inputs = {k: v.to(device) for k, v in inputs.items()}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(**inputs, use_cache=False, **keep_last_kw).logits[:, -1, :]
        torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0

        all_sids.extend(sids)
        all_lA.append(logits[:, id_A].float().cpu().numpy())
        all_lB.append(logits[:, id_B].float().cpu().numpy())
        all_y.append(labels.numpy())
        all_pure.extend(pure_flags)
        n_samples += len(sids)

    lA = np.concatenate(all_lA)
    lB = np.concatenate(all_lB)
    y = np.concatenate(all_y)
    pure = np.array(all_pure, dtype=bool)
    delta = lB - lA

    auc_all = roc_auc_score(y, delta) if len(np.unique(y)) == 2 else 0.0
    auc_pure = roc_auc_score(y[pure], delta[pure]) if np.any(pure) and len(np.unique(y[pure])) == 2 else auc_all

    df_out = pd.DataFrame({
        "sample_id": all_sids, "logit_A": lA, "logit_B": lB, "delta": delta, "is_gt_tp": y,
    })
    return df_out, auc_all, auc_pure, total_ms / max(n_samples, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--mode", type=str, default="triplet", choices=["single", "triplet"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")

    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.tokenizer.padding_side = "left"
    tpl = build_template(processor, args.mode)

    id_A = int(processor.tokenizer.encode("A", add_special_tokens=False)[0])
    id_B = int(processor.tokenizer.encode("B", add_special_tokens=False)[0])

    train_ds = S2CropDataset(os.path.join(args.output_dir, "train_s2_clean.csv"), args.mode, augment=True)
    val_ds = S2CropDataset(os.path.join(args.output_dir, "val_s2_meta.csv"), args.mode, augment=False)
    test_ds = S2CropDataset(os.path.join(args.output_dir, "test_s2_meta.csv"), args.mode, augment=False)

    collate = make_collate_fn(processor, tpl)
    use_persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, persistent_workers=use_persistent,
        collate_fn=collate, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, persistent_workers=use_persistent,
        collate_fn=collate, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.num_workers, persistent_workers=use_persistent,
        collate_fn=collate, pin_memory=True,
    )

    y_train = train_ds.df["is_gt_tp"].values
    n_neg, n_pos = np.sum(y_train == 0), np.sum(y_train == 1)
    w_neg = float(np.clip(n_pos / max(n_neg, 1), 1.0, 3.0))
    class_weights = torch.tensor([w_neg, 1.0], dtype=torch.float32, device=device)
    print(f"Clean Train Set: N={len(y_train)} (TP={n_pos}, PureFP={n_neg}) | Class Weights=[{w_neg:.2f}, 1.00]")

    base_model = AutoVLMModel.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    patch_fast_conv3d(base_model)
    fwd_params = inspect.signature(base_model.forward).parameters
    keep_last_kw = {"logits_to_keep": 1} if "logits_to_keep" in fwd_params else {}

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "linear_fc1", "linear_fc2",
    ]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(15, int(0.08 * total_steps)), num_training_steps=total_steps
    )

    mid_step = max(args.grad_accum, ((len(train_loader) // 2) // args.grad_accum) * args.grad_accum)
    eval_steps = {mid_step, len(train_loader)}

    best_pure_auc = -1.0
    best_lora_state = None
    no_improve = 0
    early_stop = False
    ckpt_dir = os.path.join(args.output_dir, f"ckpt_lora_{args.mode}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        win_losses = deque(maxlen=50)
        pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"[{args.mode}] Epoch {epoch}/{args.epochs}")

        for step, (inputs, labels, _, _) in pbar:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)

            outputs = model(**inputs, use_cache=False, **keep_last_kw)
            logits_ab = outputs.logits[:, -1, [id_A, id_B]].float()
            loss = F.cross_entropy(logits_ab, labels, weight=class_weights) / args.grad_accum
            loss.backward()
            win_losses.append(loss.item() * args.grad_accum)

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(w_loss=f"{np.mean(win_losses):.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

            if step in eval_steps:
                _, auc_all, auc_pure, _ = evaluate_loader(model, val_loader, id_A, id_B, keep_last_kw, device, desc="Val")
                print(
                    f"\n[{args.mode}] Epoch {epoch} Step {step}/{len(train_loader)} | "
                    f"Loss={np.mean(win_losses):.4f} | Val Pure-AUROC={auc_pure:.4f} | Val All-AUROC={auc_all:.4f}"
                )
                if auc_pure > best_pure_auc:
                    best_pure_auc = auc_pure
                    no_improve = 0
                    best_lora_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
                    model.save_pretrained(ckpt_dir)
                else:
                    no_improve += 1
                    if no_improve >= args.patience:
                        early_stop = True
                        break
                torch.cuda.empty_cache()
                model.train()
        if early_stop:
            break

    if best_lora_state is not None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in best_lora_state:
                    param.copy_(best_lora_state[name].to(device))

    merged_model = model.merge_and_unload()
    merged_model.gradient_checkpointing_disable()
    merged_model.eval()
    patch_fast_conv3d(merged_model)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    final_val_df, v_all, v_pure, _ = evaluate_loader(merged_model, val_loader, id_A, id_B, keep_last_kw, device, desc="Final-Val")
    final_tst_df, t_all, _, tst_ms = evaluate_loader(merged_model, test_loader, id_A, id_B, keep_last_kw, device, desc="Final-Test")
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    final_val_df.to_csv(os.path.join(args.output_dir, f"preds_lora_{args.mode}_val.csv"), index=False)
    final_tst_df.to_csv(os.path.join(args.output_dir, f"preds_lora_{args.mode}_test.csv"), index=False)

    print(
        f"Done [{args.mode.upper()}] | Val Pure-AUROC={v_pure:.4f} | Val All-AUROC={v_all:.4f} | "
        f"Test All-AUROC={t_all:.4f} | Stage-2={tst_ms:.2f} ms/box | Peak VRAM={peak_vram_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
