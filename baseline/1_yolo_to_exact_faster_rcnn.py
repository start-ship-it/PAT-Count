import os
import cv2
import shutil
import xml.etree.ElementTree as ET
from xml.dom import minidom
from tqdm import tqdm

# ==================== 配置区 ====================
# 你已经生成的、确定要用的 YOLO 数据集路径
YOLO_DATA_DIR = "/root/autodl-tmp/yolo26n/AGAR_YOLO_Format"

# Faster R-CNN 所需的 VOC 存放路径 (就在当前目录)
VOC_DATA_DIR = "./VOCdevkit/VOC2007"
# ================================================

def setup_voc_directories(base_dir):
    os.makedirs(os.path.join(base_dir, 'Annotations'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'JPEGImages'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'ImageSets', 'Main'), exist_ok=True)

def create_xml(xml_path, folder, filename, img_w, img_h, img_d, boxes):
    annotation = ET.Element('annotation')
    ET.SubElement(annotation, 'folder').text = folder
    ET.SubElement(annotation, 'filename').text = filename
    source = ET.SubElement(annotation, 'source')
    ET.SubElement(source, 'database').text = 'AGAR_Database'
    size = ET.SubElement(annotation, 'size')
    ET.SubElement(size, 'width').text = str(img_w)
    ET.SubElement(size, 'height').text = str(img_h)
    ET.SubElement(size, 'depth').text = str(img_d)
    ET.SubElement(annotation, 'segmented').text = '0'
    
    for box in boxes:
        xmin, ymin, xmax, ymax = box
        obj = ET.SubElement(annotation, 'object')
        ET.SubElement(obj, 'name').text = 'Colony'
        ET.SubElement(obj, 'pose').text = 'Unspecified'
        ET.SubElement(obj, 'truncated').text = '0'
        ET.SubElement(obj, 'difficult').text = '0'
        bndbox = ET.SubElement(obj, 'bndbox')
        ET.SubElement(bndbox, 'xmin').text = str(xmin)
        ET.SubElement(bndbox, 'ymin').text = str(ymin)
        ET.SubElement(bndbox, 'xmax').text = str(xmax)
        ET.SubElement(bndbox, 'ymax').text = str(ymax)
        
    xml_str = minidom.parseString(ET.tostring(annotation)).toprettyxml(indent="    ")
    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)

def main():
    print("🚀 开始严格按照 YOLO 划分反向生成 Faster R-CNN 数据...")
    setup_voc_directories(VOC_DATA_DIR)
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        yolo_img_dir = os.path.join(YOLO_DATA_DIR, 'images', split)
        yolo_lbl_dir = os.path.join(YOLO_DATA_DIR, 'labels', split)
        
        if not os.path.exists(yolo_img_dir):
            continue
            
        img_files = [f for f in os.listdir(yolo_img_dir) if f.endswith('.jpg')]
        
        # 直接生成 Faster R-CNN 训练读取的绝对路径文件，绕过原作者的随机切分逻辑
        output_txt_path = f"2007_{split}.txt"
        
        with open(output_txt_path, 'w', encoding='utf-8') as out_f:
            for img_name in tqdm(img_files, desc=f"处理 {split} 集"):
                base_name = os.path.splitext(img_name)[0]
                img_path = os.path.join(yolo_img_dir, img_name)
                lbl_path = os.path.join(yolo_lbl_dir, f"{base_name}.txt")
                
                # 1. 拷贝图片到 VOCdevkit
                target_img_path = os.path.join(VOC_DATA_DIR, 'JPEGImages', img_name)
                if not os.path.exists(target_img_path):
                    shutil.copy2(img_path, target_img_path)
                    
                # 2. 读取图像尺寸
                img = cv2.imread(img_path)
                img_h, img_w, img_d = img.shape
                
                # 3. 解析 YOLO txt，反归一化计算绝对坐标
                boxes = []
                # 记录写入 2007_train.txt 的单行数据: "绝对路径 xmin,ymin,xmax,ymax,class_id ..."
                line_data = [os.path.abspath(target_img_path)] 
                
                if os.path.exists(lbl_path):
                    with open(lbl_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) != 5: continue
                            
                            cx, cy, w, h = map(float, parts[1:])
                            xmin = int((cx - w / 2) * img_w)
                            ymin = int((cy - h / 2) * img_h)
                            xmax = int((cx + w / 2) * img_w)
                            ymax = int((cy + h / 2) * img_h)
                            
                            xmin, ymin = max(0, xmin), max(0, ymin)
                            xmax, ymax = min(img_w, xmax), min(img_h, ymax)
                            
                            if xmax > xmin and ymax > ymin:
                                boxes.append((xmin, ymin, xmax, ymax))
                                line_data.append(f"{xmin},{ymin},{xmax},{ymax},0")
                
                # 4. 生成 XML (后续 get_map.py 评估 mAP 时需要)
                target_xml_path = os.path.join(VOC_DATA_DIR, 'Annotations', f"{base_name}.xml")
                create_xml(target_xml_path, 'VOC2007', img_name, img_w, img_h, img_d, boxes)
                
                # 5. 写入索引文件
                out_f.write(" ".join(line_data) + "\n")
                
                # 同步生成 Main 目录下的 txt (仅写文件名)
                with open(os.path.join(VOC_DATA_DIR, 'ImageSets', 'Main', f"{split}.txt"), 'a') as main_f:
                    main_f.write(f"{base_name}\n")

    print(f"\n🎉 完美转换！")
    print(f"📌 已经为你直接生成了 2007_train.txt 和 2007_val.txt。")
    print(f"⚠️ 注意：你现在**不需要**再运行仓库里的 voc_annotation.py 了！")

if __name__ == "__main__":
    main()