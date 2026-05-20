# ====================== 工具函数 ======================
from config import DATA_YAML, BASE_DATASET, CLASS_NAMES

def create_dataset_yaml():
    """生成YOLO训练必须的dataset.yaml"""
    yaml_content = f"""
path: {BASE_DATASET}
train: train/images
val: val/images
test: test/images

names:
"""
    for k, v in CLASS_NAMES.items():
        yaml_content += f"  {k}: {v}\n"

    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write(yaml_content.strip())

    print(f"✅ 数据集yaml已生成：{DATA_YAML}")