# ====================== 数据集EDA分析 ======================
import os
import cv2
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from config import TRAIN_IMG, TRAIN_LABEL, EDA_SAVE_PATH


def run_eda():
    print("\n========== 开始数据集EDA分析 ==========")

    img_files = glob.glob(os.path.join(TRAIN_IMG, "*.jpg"))
    label_files = glob.glob(os.path.join(TRAIN_LABEL, "*.txt"))

    print(f"训练集图片：{len(img_files)} 张")
    print(f"训练集标签：{len(label_files)} 个")

    cls_counts = []
    box_counts = []
    img_sizes = []

    for txt_path in label_files:
        img_name = os.path.basename(txt_path).replace(".txt", ".jpg")
        img_path = os.path.join(TRAIN_IMG, img_name)

        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        img_sizes.append((w, h))

        with open(txt_path, "r") as f:
            lines = f.readlines()
            box_counts.append(len(lines))
            for line in lines:
                cls_id = int(line.strip().split()[0])
                cls_counts.append(cls_id)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].set_title("Class Distribution")
    sns.countplot(x=cls_counts, ax=axes[0, 0])

    axes[0, 1].set_title("Boxes per Image")
    sns.histplot(box_counts, bins=20, kde=True, ax=axes[0, 1])

    ws = [w for w, h in img_sizes]
    axes[1, 0].set_title("Image Width")
    sns.histplot(ws, bins=15, ax=axes[1, 0])

    hs = [h for w, h in img_sizes]
    axes[1, 1].set_title("Image Height")
    sns.histplot(hs, bins=15, ax=axes[1, 1])

    plt.tight_layout()
    plt.savefig(EDA_SAVE_PATH, dpi=200)
    plt.close()
    print(f"✅ EDA完成，保存到：{EDA_SAVE_PATH}")