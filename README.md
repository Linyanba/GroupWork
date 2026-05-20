<<<<<<< HEAD
# 🌱 Crop Disease Detection with Diffusion Augmentation & YOLO

> 使用 Stable Diffusion 生成不均衡类别样本，对比不同 YOLO 版本在农作物病害目标检测上的效果。

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-orange.svg)](https://github.com/ultralytics/ultralytics)
[![Diffusers](https://img.shields.io/badge/🤗-Diffusers-yellow.svg)](https://github.com/huggingface/diffusers)

## 📋 项目简介

在农作物病害目标检测任务中，各类别样本数量往往极不均衡（长尾分布），导致模型对少样本类别检测效果差。本项目通过 **Stable Diffusion** 为少样本类别生成高质量合成图像以平衡数据分布，并对比 **有无 Diffusion 增强** 两种情况下不同 YOLO 版本（YOLOv8、YOLO26）的检测性能。

## 📂 数据集

- **来源**: [Kaggle - PlantDec (andresmgs)](https://www.kaggle.com/datasets/andresmgs/plantdec)
- **任务**: 植物叶片病害目标检测（Object Detection）
- **标注格式**: YOLO 格式（`class_id x_center y_center width height`）

### 检测类别（18 类）

| ID | 类别名 | 病害/作物 |
|----|--------|----------|
| 0 | Apple_leaf | 苹果健康叶 |
| 1 | Apple_scab | 苹果黑星病 |
| 2 | Bacterial_spot | 细菌性斑点病 |
| 3 | Black_rot | 黑腐病 |
| 4 | Blueberry_leaf | 蓝莓健康叶 |
| 5 | Cedar_apple_rust | 雪松苹果锈病 |
| 6 | Cherry_leaf | 樱桃健康叶 |
| 7 | Corn_leaf_blight | 玉米大斑病 |
| 8 | Corn_common_rust | 玉米普通锈病 |
| 9 | Corn_gray_leaf_spot | 玉米灰斑病 |
| 10 | Grape_black_rot | 葡萄黑腐病 |
| 11 | Grape_esca | 葡萄埃斯卡病 |
| 12 | Grape_leaf_blight | 葡萄叶枯病 |
| 13 | Orange_haunglongbing | 柑橘黄龙病 |
| 14 | Peach_bacterial_spot | 桃细菌性斑点病 |
| 15 | Pepper_bacterial_spot | 辣椒细菌性斑点病 |
| 16 | Potato_early_blight | 马铃薯早疫病 |
| 17 | Soybean_leaf | 大豆健康叶 |

## 🏗️ 项目结构

```
.
├── config/
│   └── config.py              # 全局配置（路径、训练参数、类别名）
│
├── data/                       # 数据处理 & EDA
│   ├── dataset_yaml.py         # 生成 YOLO 训练所需的 dataset.yaml
│   ├── eda.py                  # 数据集 EDA 分析（类别分布/框数/尺寸）
│   └── data_analysis.py        # 类别分布统计与可视化
│
├── augmentation/               # Diffusion 数据增强
│   ├── diffusion_gen.py        # 纯 Stable Diffusion 生成少样本类别图像
│   └── diffusion_detect.py     # 生成 + YOLOv8 检测一体化流水线
│
├── models/                     # 模型训练 & 评估
│   ├── train.py                # 训练（YOLO26s + YOLOv8s）
│   ├── test.py                 # 测试评估（mAP / Precision / Recall）
│   └── compare.py              # 双模型指标对比 & 可视化
│
├── app/                        # 部署
│   └── app.py                  # Streamlit Web 病害检测界面
│
├── scripts/                    # 工具脚本
│   ├── concat.py               # 图片拼接（n 宫格）
│   └── yolo26_quick.py         # YOLO26 快速训练/推理测试
│
└── main.py                     # 全流程一键入口
```

## 🔬 方法论

### 实验流程

```
数据集 → EDA分析 → [分支1: 原始数据训练]   → 测试 → 结果对比
                 → [分支2: Diffusion增强 → 训练] → 测试 ↗
```

1. **数据探索 (EDA)**: 统计各类别标注框数量、每图框数分布、图像尺寸分布，识别不均衡类别
2. **Diffusion 增强**: 使用 `Stable Diffusion v1.5` 为少样本类别生成合成病害叶片图像，补充至平衡
3. **模型训练**: 分别在原始数据和增强后数据上训练 YOLOv8s 和 YOLO26s
4. **性能对比**: 对比 mAP@50、mAP@50-95、Precision、Recall 四项指标

### 技术栈

| 组件 | 技术 |
|------|------|
| 目标检测 | YOLOv8s, YOLO26s (Ultralytics) |
| 图像生成 | Stable Diffusion v1.5 (Hugging Face Diffusers) |
| 数据处理 | OpenCV, Pandas, Matplotlib, Seaborn |
| 部署演示 | Streamlit |

## 🚀 快速开始

### 环境要求

```bash
pip install ultralytics diffusers torch torchvision
pip install streamlit opencv-python pandas matplotlib seaborn
pip install accelerate transformers
```

### 1. 准备数据集

从 [Kaggle - PlantDec](https://www.kaggle.com/datasets/andresmgs/plantdec) 下载数据集，按以下结构放置：

```
/dataset/
├── train/
│   ├── images/       # 训练图片 (.jpg)
│   └── labels/       # 训练标签 (.txt, YOLO格式)
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 2. 修改配置

编辑 `config/config.py`，根据实际路径和类别修改：

```python
BASE_DATASET = "/dataset"          # 数据集根目录
MODEL_DIR = "/yolo"                # 预训练模型目录
EPOCHS = 60
BATCH = 8
CLASS_NAMES = {0: "类名1", 1: "类名2", ...}  # 自行修改
```

### 3. 运行全流程

```bash
python main.py
```

该命令将依次执行：**生成 yaml → EDA 分析 → 训练两个模型 → 测试 → 结果对比**。

### 4. 单独使用各模块

#### 仅生成 Diffusion 增强图像

```bash
python augmentation/diffusion_gen.py
```

修改脚本中的 `tasks` 列表指定需要增强的类别和生成数量。

#### 仅训练

```bash
python models/train.py
```

#### 启动 Web 检测界面

```bash
streamlit run app/app.py
```

上传叶片图片即可获得检测结果。

## 📊 预期输出

| 输出文件 | 说明 |
|----------|------|
| `/dataset/dataset.yaml` | YOLO 训练配置文件 |
| `/dataset/eda_report.png` | 数据集 EDA 分析图 |
| `/yolo/train/yolo26s/weights/best.pt` | YOLO26s 最优权重 |
| `/yolo/train/yolo8s/weights/best.pt` | YOLOv8s 最优权重 |
| `/dataset/model_compare.csv` | 双模型测试指标表格 |
| `/dataset/model_compare.png` | 双模型指标对比折线图 |

## 📝 License

本项目仅用于学术研究。数据集版权归原作者所有。

---

*Made with PyTorch, Ultralytics YOLO & Hugging Face Diffusers*
=======
# GroupWork
>>>>>>> 04870e384e3d14572a91373a397d6d0f346f91ef
