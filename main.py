# ====================== YOLO项目主入口 ======================
from data.dataset_yaml import create_dataset_yaml
from data.eda import run_eda
from models.train import train_all_models
from models.test import test_model
from models.compare import compare_results

def main():
    print("=" * 50)
    print("🚀 YOLO项目全流程启动")
    print("=" * 50)

    # 1. 生成配置文件
    create_dataset_yaml()

    # 2. 数据集EDA
    run_eda()

    # 3. 训练两个模型
    train_all_models()

    # 4. 测试模型
    m26 = test_model("yolo26s")
    m8 = test_model("yolo8s")

    # 5. 结果对比
    compare_results(m26, m8)

    print("\n🎉 全部流程执行完成！")

if __name__ == "__main__":
    main()