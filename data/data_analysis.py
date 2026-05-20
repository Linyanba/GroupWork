import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import os


label_dir = r"train/labels" 
class_count = Counter()
for txt_file in os.listdir(label_dir):
    if not txt_file.endswith(".txt"):
        continue
    with open(os.path.join(label_dir, txt_file), "r") as f:
        lines = f.readlines()
    for line in lines:
        cls_id = line.split()[0]
        class_count[cls_id] += 1


classes = sorted(class_count.keys(), key=int)
counts = [class_count[c] for c in classes]


print("📊 类别数量统计：")
total = 0
for c, cnt in zip(classes, counts):
    print(f"类别 {c} : {cnt} 个")
    total += cnt
print(f"\n✅ 总标注框：{total}")

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(12, 6))
bars = plt.bar(classes, counts, color="#4472C4", alpha=0.8)


for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{int(height)}', ha='center', va='bottom', fontsize=10)

plt.title("农作物病害数据集类别数量分布", fontsize=14)
plt.xlabel("类别 ID", fontsize=12)
plt.ylabel("标注框数量", fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig("class_distribution.png", dpi=300)
plt.show()