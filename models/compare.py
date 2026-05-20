# ====================== 双模型结果对比 ======================
import pandas as pd
import matplotlib.pyplot as plt
from config import SAVE_CSV, SAVE_PNG


def compare_results(metrics1, metrics2):
    print("\n========== 模型测试结果对比 ==========")
    df = pd.DataFrame([metrics1, metrics2])
    print(df)

    df.to_csv(SAVE_CSV, index=False)
    print(f"✅ 结果表格保存：{SAVE_CSV}")

    # 绘图
    metrics = ["mAP50", "mAP50-95", "precision", "recall"]
    x = [metrics1["model"], metrics2["model"]]

    plt.figure(figsize=(12, 6))
    for m in metrics:
        y = [metrics1[m], metrics2[m]]
        plt.plot(x, y, marker="o", linewidth=2, label=m)

    plt.title("YOLO26s vs YOLO8s Test Comparison")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.savefig(SAVE_PNG, dpi=200)
    plt.close()
    print(f"✅ 对比图保存：{SAVE_PNG}")