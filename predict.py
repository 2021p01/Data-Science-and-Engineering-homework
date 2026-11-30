import csv
import time

from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt

from PIL import Image
from ultralytics import YOLO

# ==================== 1. 路径配置 ====================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "runs" / "yolov8n_aug_cpu-2"
    / "weights" / "best.pt"
)

TEST_DIR = ROOT / "test_dataset" / "test_images"

OUTPUT_DIR = ROOT / "prediction_results"

IMAGE_SAVE_DIR = OUTPUT_DIR / "images"

SAVE_DIR = ROOT / "visualization"

IMAGE_SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAVE_DIR.mkdir(exist_ok=True)

# 预测参数
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 512

# 加载模型
model = YOLO(str(MODEL_PATH))

print("模型加载成功！")

print(
    "测试图片数量：",
    len(list(TEST_DIR.glob("*.jpg")))
)

# ==================== 2. 测试集预测 ====================

start_time = time.time()

results = model.predict(
    source=str(TEST_DIR),
    imgsz=IMAGE_SIZE,
    conf=CONF_THRESHOLD,
    iou=IOU_THRESHOLD,
    device="cpu",
    stream=True,
    save=False,
    verbose=False
)

# 记录预测结果
prediction_rows = []

# 记录每张图片的目标数量
image_rows = []

# 统计各类别预测数量
class_counts = Counter()

# 记录处理图片数量
image_count = 0

# 记录未检测到目标的图片数量
empty_count = 0

for result in results:

    filename = Path(result.path).name

    boxes = result.boxes

    image_count += 1

    object_count = len(boxes)

    if object_count == 0:
        empty_count += 1

    image_rows.append([
        filename,
        object_count
    ])

    # 遍历每个预测目标
    for box in boxes:

        class_id = int(box.cls.item())

        confidence = float(box.conf.item())

        label = model.names[class_id]

        xmin, ymin, xmax, ymax = (
            box.xyxy[0].tolist()
        )

        class_counts[label] += 1

        prediction_rows.append([
            filename,
            class_id,
            label,
            round(confidence, 6),
            round(xmin, 2),
            round(ymin, 2),
            round(xmax, 2),
            round(ymax, 2)
        ])

    # 获取带检测框的图片
    plotted_image = result.plot(
        line_width=2,
        font_size=12,
        labels=True,
        conf=True
    )

    # BGR转换为RGB
    rgb_image = plotted_image[:, :, ::-1]

    # 使用Pillow保存，兼容中文路径
    Image.fromarray(rgb_image).save(
        IMAGE_SAVE_DIR / filename
    )

    print(
        f"已处理第{image_count}张图片："
        f"{filename}，"
        f"检测目标数量：{object_count}"
    )

elapsed_time = time.time() - start_time

print("\n测试集预测完成！")

print("处理图片数量：", image_count)

print("检测目标总数量：", len(prediction_rows))

print("未检测到目标的图片数量：", empty_count)

print(f"预测总耗时：{elapsed_time:.2f} 秒")

print(
    f"平均每张图片处理耗时："
    f"{elapsed_time / image_count:.4f} 秒"
)

# ==================== 3. 保存预测结果 ====================

csv_path = OUTPUT_DIR / "predictions.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "class_id",
        "label",
        "confidence",
        "xmin",
        "ymin",
        "xmax",
        "ymax"
    ])

    writer.writerows(prediction_rows)

# 保存每张图片的检测数量
with open(
    OUTPUT_DIR / "image_summary.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "object_count"
    ])

    writer.writerows(image_rows)

print("\n预测结果CSV保存成功！")

print("\n各类别预测数量：")

for label, count in class_counts.most_common():

    print(f"{label:22s}: {count}")

# ==================== 4. 预测类别分布 ====================

# 包含所有22种类别
names = [
    model.names[i]
    for i in sorted(model.names.keys())
]

# 按预测数量降序排列
names.sort(
    key=lambda name: class_counts[name],
    reverse=True
)

counts = [
    class_counts[name]
    for name in names
]

fig, ax = plt.subplots(figsize=(12, 9))

bars = ax.barh(
    names,
    counts,
    color="steelblue",
    edgecolor="black"
)

ax.invert_yaxis()

ax.bar_label(bars, padding=3)

ax.set_title(
    "Test Dataset Prediction Distribution"
)

ax.set_xlabel("Number of Predicted Objects")
ax.set_ylabel("Class Name")

ax.set_xlim(0, max(max(counts) * 1.15, 1))

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "prediction_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("预测类别分布图保存成功！")

# ==================== 5. 检测效果对比 ====================

test_images = sorted(TEST_DIR.glob("*.jpg"))

# 均匀选择4张图片
indices = [
    0,
    len(test_images) // 3,
    len(test_images) * 2 // 3,
    len(test_images) - 1
]

sample_images = [
    test_images[i] for i in indices
]

fig, axes = plt.subplots(
    4, 2,
    figsize=(16, 18)
)

for i, image_path in enumerate(sample_images):

    # 读取原始图片
    with Image.open(image_path) as img:
        original_image = img.convert("RGB")

    # 读取预测图片
    predicted_path = (
        IMAGE_SAVE_DIR / image_path.name
    )

    with Image.open(predicted_path) as img:
        predicted_image = img.convert("RGB")

    # 左侧展示原始图片
    axes[i, 0].imshow(original_image)

    axes[i, 0].set_title(
        f"Original - {image_path.name}"
    )

    axes[i, 0].axis("off")

    # 右侧展示检测图片
    axes[i, 1].imshow(predicted_image)

    axes[i, 1].set_title(
        f"Prediction - {image_path.name}"
    )

    axes[i, 1].axis("off")

fig.suptitle(
    "YOLOv8n Traffic Detection Results",
    fontsize=20
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "prediction_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n检测效果对比图保存成功！")