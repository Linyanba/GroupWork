# ====================== 模型训练 ======================
from ultralytics import YOLO
from config import (
    DATA_YAML, EPOCHS, IMGSZ, BATCH, DEVICE,
    TRAIN_PROJECT, MODEL_YOLO26S, MODEL_YOLO8S
)

def train_single_model(weight_path, model_name):
    print(f"\n========== 训练模型：{model_name} ==========")
    model = YOLO(weight_path)
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        patience=10,
        save=True,
        project=TRAIN_PROJECT,
        name=model_name
    )
    print(f"✅ {model_name} 训练完成！")

def train_all_models():
    train_single_model(MODEL_YOLO26S, "yolo26s")
    train_single_model(MODEL_YOLO8S, "yolo8s")