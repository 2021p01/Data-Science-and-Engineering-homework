import json
import math
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

# ==================== 1. 路径配置 ====================

# 获取当前项目的根目录
ROOT = Path(__file__).resolve().parent

# 训练集图片路径
TRAIN_DIR = ROOT / "train_dataset" / "train_images"

# 测试集图片路径
TEST_DIR = ROOT / "test_dataset" / "test_images"

# JSON标注文件路径
JSON_PATH = ROOT / "train_dataset" / "train.json"

# 可视化结果保存路径
SAVE_DIR = ROOT / "visualization"

# 创建可视化目录
SAVE_DIR.mkdir(exist_ok=True)

print("项目根目录：", ROOT)
print("训练集路径：", TRAIN_DIR)
print("测试集路径：", TEST_DIR)
print("标注文件路径：", JSON_PATH)


# ==================== 2. 数据集读取 ====================

# 读取JSON标注文件
with open(JSON_PATH, "r", encoding="utf-8-sig") as f:
    data = json.load(f)

# 获取全部目标标注
annotations = data["annotations"]

# 获取训练集和测试集的所有jpg图片
train_images = sorted(TRAIN_DIR.glob("*.jpg"))
test_images = sorted(TEST_DIR.glob("*.jpg"))

# 输出数据集基本信息
print("\n" + "=" * 50)
print("数据集基本信息")
print("=" * 50)

print("训练集图片数量：", len(train_images))
print("测试集图片数量：", len(test_images))
print("目标标注总数量：", len(annotations))

# 统计标注文件中不同图片的数量
annotated_images = {
    item["filename"] for item in annotations
}

print("已标注图片数量：", len(annotated_images))

# 计算平均每张图片的目标数量
average_objects = len(annotations) / len(annotated_images)

print(f"平均每张图片目标数量：{average_objects:.2f}")

# 查看第一条标注记录
print("\n第一条标注信息：")

print(json.dumps(
    annotations[0],
    indent=4,
    ensure_ascii=False
))


# ==================== 3. 类别信息统计 ====================

# 提取每个目标的类别名称
labels = [item["label"] for item in annotations]

# 统计每种类别出现的次数
class_counts = Counter(labels)

# 获取所有类别，并按照名称排序
class_names = sorted(class_counts.keys())

print("\n" + "=" * 50)
print("数据集类别统计")
print("=" * 50)

print("目标类别总数：", len(class_names))

# 为每种类别分配唯一编号
class_to_id = {
    name: i for i, name in enumerate(class_names)
}

print("\n类别编号、类别名称及目标数量：\n")

for name in class_names:

    class_id = class_to_id[name]
    count = class_counts[name]

    print(f"{class_id:2d}  {name:20s}  {count:6d}")

print("\n类别统计完成！")

# ==================== 4. 类别分布可视化 ====================

# 按照目标数量从大到小排序
sorted_counts = class_counts.most_common()

# 提取类别名称和目标数量
names = [item[0] for item in sorted_counts]
counts = [item[1] for item in sorted_counts]

# 创建画布
fig, ax = plt.subplots(figsize=(12, 9))

# 绘制横向柱状图
bars = ax.barh(
    names,
    counts,
    color="steelblue",
    edgecolor="black",
    alpha=0.85
)

# 数量最多的类别显示在最上方
ax.invert_yaxis()

# 添加图表标题
ax.set_title(
    "Original Dataset Class Distribution",
    fontsize=18
)

# 设置坐标轴名称
ax.set_xlabel("Number of Objects", fontsize=12)
ax.set_ylabel("Class Name", fontsize=12)

# 在柱状图旁边显示具体数值
ax.bar_label(bars, padding=3, fontsize=10)

# 设置横坐标范围
ax.set_xlim(0, max(counts) * 1.15)

# 添加网格线
ax.grid(axis="x", linestyle="--", alpha=0.3)

# 自动调整布局
plt.tight_layout()

# 保存可视化图片
plt.savefig(
    SAVE_DIR / "class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n类别分布图保存成功！")

# 显示图像
#plt.show()
plt.close()

# ==================== 5. 图片完整性检查 ====================

print("\n" + "=" * 50)
print("图片完整性检查")
print("=" * 50)

# 保存每张图片的宽度和高度
image_sizes = {}

# 保存损坏图片的名称
damaged_images = []

for image_path in train_images:

    try:
        with Image.open(image_path) as img:

            # 获取图片尺寸
            width, height = img.size

            # 检查图片是否能够正常解码
            img.load()

            image_sizes[image_path.name] = (
                width, height
            )

    except Exception as e:
        damaged_images.append(image_path.name)

        print(f"损坏图片：{image_path.name}")
        print(f"错误原因：{e}")

print("正常图片数量：", len(image_sizes))
print("损坏图片数量：", len(damaged_images))

# 统计图片尺寸分布
size_counts = Counter(image_sizes.values())

print("\n图片尺寸分布：")

for size, count in size_counts.most_common():

    print(
        f"宽度：{size[0]}，"
        f"高度：{size[1]}，"
        f"数量：{count}"
    )

# ==================== 6. 标注数据清洗 ====================

print("\n" + "=" * 50)
print("标注数据清洗")
print("=" * 50)

valid_annotations = []
invalid_annotations = []

# 记录异常原因
error_counts = Counter()

# 记录坐标修正次数
corrected_count = 0

for item in annotations:

    # 获取图片名称
    filename = Path(
        item["filename"].replace("\\", "/")
    ).name

    # 检查对应图片是否正常
    if filename not in image_sizes:
        invalid_annotations.append(item)
        error_counts["图片缺失或损坏"] += 1
        continue

    box = item["box"]

    coords = [
        box["xmin"],
        box["ymin"],
        box["xmax"],
        box["ymax"]
    ]

    # 检查坐标是否为空或非法数值
    if not all(
        isinstance(v, (int, float))
        and math.isfinite(v)
        for v in coords
    ):
        invalid_annotations.append(item)
        error_counts["空坐标或非法数值"] += 1
        continue

    xmin, ymin, xmax, ymax = coords

    # 检查矩形框宽度和高度
    if xmax <= xmin or ymax <= ymin:
        invalid_annotations.append(item)
        error_counts["矩形框尺寸异常"] += 1
        continue

    # 获取真实图片尺寸
    width, height = image_sizes[filename]

    # 将坐标限制在图片范围内
    xmin = max(0, min(xmin, width))
    ymin = max(0, min(ymin, height))
    xmax = max(0, min(xmax, width))
    ymax = max(0, min(ymax, height))

    # 裁剪后再次检查矩形框
    if xmax <= xmin or ymax <= ymin:
        invalid_annotations.append(item)
        error_counts["裁剪后矩形框无效"] += 1
        continue

    # 统计坐标被修正的标注数量
    if [xmin, ymin, xmax, ymax] != coords:
        corrected_count += 1

    # 创建新的标注记录
    new_item = item.copy()

    new_item["box"] = {
        "xmin": xmin,
        "ymin": ymin,
        "xmax": xmax,
        "ymax": ymax
    }

    valid_annotations.append(new_item)

# 输出清洗结果
print("原始标注数量：", len(annotations))
print("有效标注数量：", len(valid_annotations))
print("异常标注数量：", len(invalid_annotations))
print("坐标修正数量：", corrected_count)

print("\n异常原因统计：")

for reason, count in error_counts.items():
    print(f"{reason}：{count}")

print("\n异常标注详情：")

for item in invalid_annotations:
    print(item)

# ==================== 7. 保存清洗结果 ====================

PROCESSED_DIR = ROOT / "processed_data"

PROCESSED_DIR.mkdir(exist_ok=True)

# 保存有效标注
cleaned_data = {
    "annotations": valid_annotations
}

with open(
    PROCESSED_DIR / "cleaned_train.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        cleaned_data,
        f,
        ensure_ascii=False,
        indent=4
    )

# 保存异常标注
with open(
    PROCESSED_DIR / "invalid_annotations.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        invalid_annotations,
        f,
        ensure_ascii=False,
        indent=4
    )

# 保存类别编号映射
with open(
    PROCESSED_DIR / "class_mapping.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        class_to_id,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n清洗后的数据保存成功！")
print("保存目录：", PROCESSED_DIR)

# ==================== 8. 原始标注可视化 ====================

print("\n" + "=" * 50)
print("原始标注可视化")
print("=" * 50)

# 选择需要展示的图片
sample_name = "00002.jpg"

sample_path = TRAIN_DIR / sample_name

# 读取图片
with Image.open(sample_path) as img:
    original_image = img.convert("RGB")

# 复制原始图片
marked_image = original_image.copy()

# 创建绘图对象
draw = ImageDraw.Draw(marked_image)

# 获取该图片对应的所有有效标注
sample_annotations = [

    item for item in valid_annotations

    if Path(
        item["filename"].replace("\\", "/")
    ).name == sample_name

]

# 为不同类别设置不同颜色
cmap = plt.get_cmap("tab20")

class_colors = {}

for name, class_id in class_to_id.items():

    rgba = cmap(class_id % 20)

    class_colors[name] = tuple(
        int(v * 255) for v in rgba[:3]
    )

# 遍历图片中的所有目标
for item in sample_annotations:

    box = item["box"]
    label = item["label"]

    xmin = box["xmin"]
    ymin = box["ymin"]
    xmax = box["xmax"]
    ymax = box["ymax"]

    color = class_colors[label]

    # 绘制矩形框
    draw.rectangle(
        [xmin, ymin, xmax, ymax],
        outline=color,
        width=3
    )

    # 绘制类别名称
    draw.text(
        (xmin, max(0, ymin - 14)),
        label,
        fill=color
    )

print("样本图片名称：", sample_name)
print("图片尺寸：", original_image.size)
print("目标数量：", len(sample_annotations))

# 创建对比图
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 7)
)

# 展示原始图片
axes[0].imshow(original_image)
axes[0].set_title("Original Image")
axes[0].axis("off")

# 展示带标注的图片
axes[1].imshow(marked_image)
axes[1].set_title("Annotated Image")
axes[1].axis("off")

plt.tight_layout()

# 保存对比图
plt.savefig(
    SAVE_DIR / "annotation_visualization.png",
    dpi=300,
    bbox_inches="tight"
)

print("标注可视化图片保存成功！")

plt.show()