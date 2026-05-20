# ====================== 全局配置文件 ======================
import os

__all__ = [
    "BASE_DATASET", "TRAIN_IMG", "TRAIN_LABEL", "DATA_YAML",
    "MODEL_DIR", "MODEL_YOLO26S", "MODEL_YOLO8S",
    "EPOCHS", "IMGSZ", "BATCH", "DEVICE",
    "TRAIN_PROJECT", "SAVE_CSV", "SAVE_PNG", "EDA_SAVE_PATH",
    "CLASS_NAMES",
]

# 数据集路径
BASE_DATASET = "/dataset"
TRAIN_IMG = os.path.join(BASE_DATASET, "train/images")
TRAIN_LABEL = os.path.join(BASE_DATASET, "train/labels")
DATA_YAML = os.path.join(BASE_DATASET, "dataset.yaml")

# 模型路径
MODEL_DIR = "/yolo"
MODEL_YOLO26S = os.path.join(MODEL_DIR, "yolo26s.pt")
MODEL_YOLO8S = os.path.join(MODEL_DIR, "yolo8s.pt")

# 训练参数
EPOCHS = 60
IMGSZ = 640
BATCH = 8
DEVICE = 0

# 输出路径
TRAIN_PROJECT = "/yolo/train"
SAVE_CSV = "/dataset/model_compare.csv"
SAVE_PNG = "/dataset/model_compare.png"
EDA_SAVE_PATH = "/dataset/eda_report.png"

# 数据集类别（自行修改！）
CLASS_NAMES = {
    0: "person",
    1: "car",
    2: "sign"
}