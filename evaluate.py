from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO

# ==================== 1. 路径配置 ====================

ROOT = Path(__file__).resolve().parent

RUN_DIR = ROOT / "runs" / "yolov8n_aug_cpu-2"

MODEL_PATH = RUN_DIR / "weights" / "best.pt"

CSV_PATH = RUN_DIR / "results.csv"

DATA_PATH = ROOT / "dataset" / "data_aug.yaml"

SAVE_DIR = ROOT / "visualization"

SAVE_DIR.mkdir(exist_ok=True)


# ==================== 2. 读取训练结果 ====================

df = pd.read_csv(CSV_PATH)

# 去除列名称中的多余空格
df.columns = df.columns.str.strip()

print("=" * 60)
print("模型训练结果分析")
print("=" * 60)

print("实际训练轮数：", len(df))

# 获取mAP50-95最高的轮次
best_index = df["metrics/mAP50-95(B)"].idxmax()

best_epoch = df.loc[best_index]

print("最佳训练轮次：", int(best_epoch["epoch"]))

print("\n最佳轮次的评价指标：")

print("Precision：",
      best_epoch["metrics/precision(B)"])

print("Recall：",
      best_epoch["metrics/recall(B)"])

print("mAP50：",
      best_epoch["metrics/mAP50(B)"])

print("mAP50-95：",
      best_epoch["metrics/mAP50-95(B)"])


# ==================== 3. 训练结果可视化 ====================

epochs = df["epoch"]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

# 训练损失
axes[0, 0].plot(
    epochs,
    df["train/box_loss"],
    marker="o",
    label="Box Loss"
)

axes[0, 0].plot(
    epochs,
    df["train/cls_loss"],
    marker="s",
    label="Cls Loss"
)

axes[0, 0].plot(
    epochs,
    df["train/dfl_loss"],
    marker="^",
    label="DFL Loss"
)

axes[0, 0].set_title("Training Loss")
axes[0, 0].legend()

# 验证损失
axes[0, 1].plot(
    epochs,
    df["val/box_loss"],
    marker="o",
    label="Box Loss"
)

axes[0, 1].plot(
    epochs,
    df["val/cls_loss"],
    marker="s",
    label="Cls Loss"
)

axes[0, 1].plot(
    epochs,
    df["val/dfl_loss"],
    marker="^",
    label="DFL Loss"
)

axes[0, 1].set_title("Validation Loss")
axes[0, 1].legend()

# Precision和Recall
axes[1, 0].plot(
    epochs,
    df["metrics/precision(B)"],
    marker="o",
    label="Precision"
)

axes[1, 0].plot(
    epochs,
    df["metrics/recall(B)"],
    marker="s",
    label="Recall"
)

axes[1, 0].set_title("Precision and Recall")
axes[1, 0].legend()

# mAP变化
axes[1, 1].plot(
    epochs,
    df["metrics/mAP50(B)"],
    marker="o",
    label="mAP50"
)

axes[1, 1].plot(
    epochs,
    df["metrics/mAP50-95(B)"],
    marker="s",
    label="mAP50-95"
)

axes[1, 1].set_title("Mean Average Precision")
axes[1, 1].legend()

# 标记最佳轮次
axes[1, 1].axvline(
    int(best_epoch["epoch"]),
    color="red",
    linestyle="--",
    alpha=0.6,
    label="Best Epoch"
)

axes[1, 1].legend()

# 统一图表格式
for ax in axes.flat:

    ax.set_xlabel("Epoch")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.3)

fig.suptitle(
    "YOLOv8n Training Performance",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "training_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n训练性能分析图保存成功！")

# ==================== 4. 最佳模型验证 ====================

print("\n" + "=" * 60)
print("最佳模型性能评估")
print("=" * 60)

# 加载训练好的模型
model = YOLO(str(MODEL_PATH))

# 在验证集上评估
metrics = model.val(
    data=str(DATA_PATH),
    split="val",
    imgsz=512,
    batch=4,
    device="cpu",
    workers=0,
    plots=True,
    project=str(ROOT / "runs"),
    name="evaluation",
    exist_ok=False
)

print("\n最终模型评价指标：")

print(f"Precision：{metrics.box.mp:.4f}")
print(f"Recall：{metrics.box.mr:.4f}")
print(f"mAP50：{metrics.box.map50:.4f}")
print(f"mAP50-95：{metrics.box.map:.4f}")

print("\n模型性能评估完成！")