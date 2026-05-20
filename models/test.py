# ====================== 模型测试 ======================
from ultralytics import YOLO
from config import DATA_YAML, IMGSZ, BATCH, DEVICE, TRAIN_PROJECT


def test_model(model_name):
    best_pt = f"{TRAIN_PROJECT}/{model_name}/weights/best.pt"
    print(f"\n========== 测试模型：{model_name} ==========")

    model = YOLO(best_pt)
    res = model.test(
        data=DATA_YAML,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        save_json=True
    )

    metrics = {
        "model": model_name,
        "mAP50": round(res.box.map50, 4),
        "mAP50-95": round(res.box.map, 4),
        "precision": round(res.box.p, 4),
        "recall": round(res.box.r, 4)
    }
    return metrics