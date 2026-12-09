import os
import json
import re
import shutil
import cv2
import random
from tqdm import tqdm

RAW_DATA_DIR = "/root/autodl-tmp/AGAR/raw/extracted_data/dataset"
YOLO_DATA_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format"

SPLIT_RATIO = {'train': 0.8, 'val': 0.1, 'test': 0.1}
RANDOM_SEED = 42


def get_category_and_status(file_id):
    if 1 <= file_id <= 2088:
        cat = "bright"
        status = "uncountable" if 1303 <= file_id <= 2088 else "valid"
    elif 2089 <= file_id <= 11737:
        cat = "dark"
        status = "uncountable" if 8710 <= file_id <= 11737 else "valid"
    elif 11738 <= file_id <= 12731:
        cat = "vague"
        status = "uncountable" if 12618 <= file_id <= 12731 else "valid"
    elif 12732 <= file_id <= 18000:
        cat = "lower-resolution"
        status = "uncountable" if 17418 <= file_id <= 18000 else "valid"
    else:
        cat = "unknown"
        status = "unknown"
    return cat, status


def setup_directories(base_dir):
    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(base_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(base_dir, 'labels', split), exist_ok=True)


def process_file(img_path, json_path, output_img_dir, output_lbl_dir):
    img_name = os.path.basename(img_path)
    base_name = os.path.splitext(img_name)[0]

    target_img_path = os.path.join(output_img_dir, img_name)
    if not os.path.exists(target_img_path):
        shutil.copy2(img_path, target_img_path)

    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Unable to read image {img_path}")
        return
    img_h, img_w = img.shape[:2]

    target_lbl_path = os.path.join(output_lbl_dir, f"{base_name}.txt")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    labels = data.get('labels', [])

    with open(target_lbl_path, 'w', encoding='utf-8') as out_f:
        for label in labels:
            x_tl, y_tl = label.get('x', 0), label.get('y', 0)
            w, h = label.get('width', 0), label.get('height', 0)

            if w <= 0 or h <= 0:
                continue

            x_center = (x_tl + w / 2.0) / img_w
            y_center = (y_tl + h / 2.0) / img_h
            w_norm = w / img_w
            h_norm = h / img_h

            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            w_norm = max(0.0, min(1.0, w_norm))
            h_norm = max(0.0, min(1.0, h_norm))

            out_f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")


def main():
    random.seed(RANDOM_SEED)
    print(f"Loading data from {RAW_DATA_DIR}...")
    setup_directories(YOLO_DATA_DIR)

    all_jsons = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.json')]
    categorized_files = {'bright': [], 'dark': [], 'vague': [], 'lower-resolution': []}

    print("Scanning files and filtering out uncountable samples...")
    for json_file in all_jsons:
        match = re.search(r'(\d+)', json_file)
        if not match:
            continue
        file_id = int(match.group(1))

        cat, status = get_category_and_status(file_id)
        if status == "valid" and cat in categorized_files:
            categorized_files[cat].append(json_file)

    print(f"Creating target directory: {YOLO_DATA_DIR}")
    for cat, files in categorized_files.items():
        random.shuffle(files)
        total = len(files)
        train_end = int(total * SPLIT_RATIO['train'])
        val_end = train_end + int(total * SPLIT_RATIO['val'])

        splits_map = {
            'train': files[:train_end],
            'val': files[train_end:val_end],
            'test': files[val_end:]
        }

        print(f"  ├─ {cat}: train={len(splits_map['train'])} | val={len(splits_map['val'])} | test={len(splits_map['test'])}")

        for split_name, split_files in splits_map.items():
            out_img_dir = os.path.join(YOLO_DATA_DIR, 'images', split_name)
            out_lbl_dir = os.path.join(YOLO_DATA_DIR, 'labels', split_name)

            for j_file in tqdm(split_files, desc=f"Converting {cat}-{split_name}", leave=False):
                j_path = os.path.join(RAW_DATA_DIR, j_file)
                i_path = os.path.join(RAW_DATA_DIR, j_file.replace('.json', '.jpg'))
                if os.path.exists(i_path):
                    process_file(i_path, j_path, out_img_dir, out_lbl_dir)

    yaml_path = os.path.join(YOLO_DATA_DIR, 'agar_dataset.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as yf:
        yf.write(f"path: {YOLO_DATA_DIR}\n")
        yf.write("train: images/train\n")
        yf.write("val: images/val\n")
        yf.write("test: images/test\n\n")
        yf.write("names:\n")
        yf.write("  0: colony\n")

    print("\nConversion completed.")
    print(f"Dataset and config saved to: {YOLO_DATA_DIR}")
    print("Next step: Start YOLO training using agar_dataset.yaml.")


if __name__ == "__main__":
    main()
