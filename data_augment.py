import json
import random
import yaml

from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageEnhance

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ==================== 1. 路径配置 ====================

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"

# 原始训练集路径
IMAGE_DIR = DATASET_DIR / "images" / "train"
LABEL_DIR = DATASET_DIR / "labels" / "train"

# 增强后的图片和标签保存路径
AUG_IMAGE_DIR = DATASET_DIR / "images" / "train_aug"
AUG_LABEL_DIR = DATASET_DIR / "labels" / "train_aug"

SAVE_DIR = ROOT / "visualization"

CLASS_PATH = ROOT / "processed_data" / "class_mapping.json"

# 数据增强参数
SEED = 42
RARE_THRESHOLD = 100
MAX_IMAGES_PER_CLASS = 10

rng = random.Random(SEED)

# 创建保存目录
AUG_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
AUG_LABEL_DIR.mkdir(parents=True, exist_ok=True)
SAVE_DIR.mkdir(exist_ok=True)

# 防止重复运行时混入旧的增强样本
if any(AUG_IMAGE_DIR.glob("*.jpg")) or any(AUG_LABEL_DIR.glob("*.txt")):
    raise RuntimeError(
        "增强目录已有数据，请先检查并清理两个train_aug目录"
    )

# 读取类别映射
with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_to_id = json.load(f)

id_to_class = {
    value: key for key, value in class_to_id.items()
}

print("数据增强环境初始化完成！")


# ==================== 2. 读取YOLO标签 ====================

def read_labels(label_path):

    labels = []

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            values = line.strip().split()

            class_id = int(values[0])

            x, y, w, h = map(float, values[1:])

            labels.append(
                [class_id, x, y, w, h]
            )

    return labels


# 保存YOLO标签
def save_labels(labels, label_path):

    with open(label_path, "w", encoding="utf-8") as f:

        for class_id, x, y, w, h in labels:

            f.write(
                f"{class_id} "
                f"{x:.8f} "
                f"{y:.8f} "
                f"{w:.8f} "
                f"{h:.8f}\n"
            )


# 获取训练图片
train_images = sorted(IMAGE_DIR.glob("*.jpg"))

# 保存图片对应的标注
image_labels = {}

# 统计原始类别数量
original_counts = Counter()

for image_path in train_images:

    label_path = LABEL_DIR / (image_path.stem + ".txt")

    labels = read_labels(label_path)

    image_labels[image_path] = labels

    for label in labels:

        original_counts[label[0]] += 1

print("\n原始训练图片数量：", len(train_images))
print("原始训练目标数量：", sum(original_counts.values()))

# ==================== 3. 水平翻转 ====================

def horizontal_flip(image, labels):

    # 水平翻转图像
    new_image = image.transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
    )

    new_labels = []

    for class_id, x, y, w, h in labels:

        new_x = 1 - x

        new_labels.append(
            [class_id, new_x, y, w, h]
        )

    return new_image, new_labels


# ==================== 4. 亮度与对比度增强 ====================

def brightness_contrast(image, labels):

    # 随机生成亮度系数
    brightness_factor = rng.uniform(0.7, 1.3)

    # 随机生成对比度系数
    contrast_factor = rng.uniform(0.8, 1.2)

    # 调整亮度
    new_image = ImageEnhance.Brightness(
        image
    ).enhance(brightness_factor)

    # 调整对比度
    new_image = ImageEnhance.Contrast(
        new_image
    ).enhance(contrast_factor)

    # 标注坐标保持不变
    new_labels = [
        label.copy() for label in labels
    ]

    return new_image, new_labels

# ==================== 5. 随机缩放与平移 ====================

def scale_translate(image, labels):

    width, height = image.size

    # 随机缩放比例
    scale = rng.uniform(0.8, 0.95)

    new_width = int(width * scale)
    new_height = int(height * scale)

    # 计算实际缩放比例
    scale_x = new_width / width
    scale_y = new_height / height

    # 等比例缩放图像
    resized_image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # 随机选择平移距离
    dx = rng.randint(0, width - new_width)
    dy = rng.randint(0, height - new_height)

    # 创建灰色背景画布
    new_image = Image.new(
        "RGB",
        (width, height),
        (114, 114, 114)
    )

    # 将缩放图片放到新画布中
    new_image.paste(
        resized_image,
        (dx, dy)
    )

    # 同步转换标签坐标
    new_labels = []

    for class_id, x, y, w, h in labels:

        new_x = x * scale_x + dx / width
        new_y = y * scale_y + dy / height

        new_w = w * scale_x
        new_h = h * scale_y

        new_labels.append(
            [
                class_id,
                new_x,
                new_y,
                new_w,
                new_h
            ]
        )

    return new_image, new_labels

# ==================== 6. 筛选稀有类别 ====================

rare_classes = [
    class_id
    for class_id in id_to_class
    if 0 < original_counts[class_id] < RARE_THRESHOLD
]

print("\n" + "=" * 50)
print("稀有类别统计")
print("=" * 50)

for class_id in rare_classes:

    print(
        id_to_class[class_id],
        "：",
        original_counts[class_id]
    )

# 记录每种类别对应的图片
class_images = defaultdict(list)

for image_path, labels in image_labels.items():

    image_class_ids = {
        label[0] for label in labels
    }

    for class_id in image_class_ids:

        class_images[class_id].append(image_path)

# 选择需要增强的图片
selected_images = set()

for class_id in rare_classes:

    candidates = class_images[class_id]

    sample_count = min(
        len(candidates),
        MAX_IMAGES_PER_CLASS
    )

    samples = rng.sample(
        candidates,
        sample_count
    )

    selected_images.update(samples)

selected_images = sorted(selected_images)

print("\n稀有类别数量：", len(rare_classes))
print("选中的原始图片数量：", len(selected_images))

# ==================== 7. 执行数据增强 ====================

augment_methods = {
    "flip": horizontal_flip,
    "brightness": brightness_contrast,
    "scale": scale_translate
}

# 统计新增目标数量
augmented_counts = Counter()

# 统计新增图片数量
augmented_image_count = 0

# 保存增强对比图需要的样本
preview_images = []

# 优先选择最稀有类别的图片进行展示
rarest_class = min(
    rare_classes,
    key=lambda cid: original_counts[cid]
)

preview_path = next(
    path for path in selected_images
    if any(
        label[0] == rarest_class
        for label in image_labels[path]
    )
)

for image_path in selected_images:

    with Image.open(image_path) as img:

        image = img.convert("RGB")

    labels = image_labels[image_path]

    # 保存原始对比样本
    if image_path == preview_path:

        preview_images.append(
            ("Original", image.copy(), labels)
        )

    # 依次执行三种增强
    for method_name, method in augment_methods.items():

        new_image, new_labels = method(
            image,
            labels
        )

        # 检查增强后的标签是否合法
        for class_id, x, y, w, h in new_labels:

            assert class_id in id_to_class

            assert 0 <= x <= 1
            assert 0 <= y <= 1
            assert 0 < w <= 1
            assert 0 < h <= 1

            # 检查矩形框是否越界
            assert x - w / 2 >= -1e-6
            assert y - h / 2 >= -1e-6
            assert x + w / 2 <= 1 + 1e-6
            assert y + h / 2 <= 1 + 1e-6

        # 生成增强图片名称
        new_name = (
            f"{image_path.stem}_{method_name}"
        )

        # 保存增强后的图片
        new_image.save(
            AUG_IMAGE_DIR / f"{new_name}.jpg",
            quality=95
        )

        # 保存对应的YOLO标签
        save_labels(
            new_labels,
            AUG_LABEL_DIR / f"{new_name}.txt"
        )

        # 统计新增目标
        for label in new_labels:

            augmented_counts[label[0]] += 1

        augmented_image_count += 1

        # 保存增强对比样本
        if image_path == preview_path:

            preview_images.append(
                (
                    method_name,
                    new_image.copy(),
                    new_labels
                )
            )

print("\n" + "=" * 50)
print("数据增强结果")
print("=" * 50)

print("原始训练图片数量：", len(train_images))
print("新增增强图片数量：", augmented_image_count)

print(
    "增强后训练图片总数：",
    len(train_images) + augmented_image_count
)

print("原始目标数量：", sum(original_counts.values()))
print("新增目标数量：", sum(augmented_counts.values()))

print(
    "增强后目标总数：",
    sum(original_counts.values())
    + sum(augmented_counts.values())
)

# ==================== 8. 增强效果可视化 ====================

def draw_boxes(ax, image, labels, title):

    width, height = image.size

    ax.imshow(image)

    cmap = plt.get_cmap("tab20")

    for class_id, x, y, w, h in labels:

        # YOLO坐标转换回像素坐标
        xmin = (x - w / 2) * width
        ymin = (y - h / 2) * height

        box_width = w * width
        box_height = h * height

        color = cmap(class_id % 20)

        rect = Rectangle(
            (xmin, ymin),
            box_width,
            box_height,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none"
        )

        ax.add_patch(rect)

        ax.text(
            xmin,
            max(0, ymin - 4),
            id_to_class[class_id],
            color="white",
            fontsize=7,
            bbox={
                "facecolor": color,
                "alpha": 0.8,
                "pad": 1
            }
        )

    ax.set_title(title)
    ax.axis("off")


# 创建2行2列对比图
fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 10)
)

titles = {
    "Original": "Original Image",
    "flip": "Horizontal Flip",
    "brightness": "Brightness and Contrast",
    "scale": "Scale and Translation"
}

for ax, item in zip(axes.flat, preview_images):

    name, image, labels = item

    draw_boxes(
        ax,
        image,
        labels,
        titles[name]
    )

fig.suptitle(
    f"Data Augmentation Comparison - {preview_path.name}",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "augmentation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n增强效果对比图保存成功！")

# ==================== 8. 增强效果可视化 ====================

def draw_boxes(ax, image, labels, title):

    width, height = image.size

    ax.imshow(image)

    cmap = plt.get_cmap("tab20")

    for class_id, x, y, w, h in labels:

        # YOLO坐标转换回像素坐标
        xmin = (x - w / 2) * width
        ymin = (y - h / 2) * height

        box_width = w * width
        box_height = h * height

        color = cmap(class_id % 20)

        rect = Rectangle(
            (xmin, ymin),
            box_width,
            box_height,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none"
        )

        ax.add_patch(rect)

        ax.text(
            xmin,
            max(0, ymin - 4),
            id_to_class[class_id],
            color="white",
            fontsize=7,
            bbox={
                "facecolor": color,
                "alpha": 0.8,
                "pad": 1
            }
        )

    ax.set_title(title)
    ax.axis("off")


# 创建2行2列对比图
fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 10)
)

titles = {
    "Original": "Original Image",
    "flip": "Horizontal Flip",
    "brightness": "Brightness and Contrast",
    "scale": "Scale and Translation"
}

for ax, item in zip(axes.flat, preview_images):

    name, image, labels = item

    draw_boxes(
        ax,
        image,
        labels,
        titles[name]
    )

fig.suptitle(
    f"Data Augmentation Comparison - {preview_path.name}",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "augmentation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n增强效果对比图保存成功！")


# ==================== 9. 类别分布对比 ====================

class_ids = sorted(id_to_class.keys())

names = [
    id_to_class[cid] for cid in class_ids
]

before_counts = [
    original_counts[cid] for cid in class_ids
]

after_counts = [
    original_counts[cid] + augmented_counts[cid]
    for cid in class_ids
]

positions = list(range(len(class_ids)))

fig, ax = plt.subplots(figsize=(13, 10))

ax.barh(
    [p - 0.18 for p in positions],
    before_counts,
    height=0.35,
    color="steelblue",
    label="Before Augmentation"
)

ax.barh(
    [p + 0.18 for p in positions],
    after_counts,
    height=0.35,
    color="orange",
    label="After Augmentation"
)

ax.set_yticks(positions)
ax.set_yticklabels(names)

# 使用对数坐标，方便观察少数类别
ax.set_xscale("log")

ax.invert_yaxis()

ax.set_xlabel("Number of Objects (Log Scale)")
ax.set_ylabel("Class Name")

ax.set_title(
    "Class Distribution Before and After Augmentation"
)

ax.legend()

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "augmentation_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 输出增强前后统计结果
print("\n" + "=" * 60)
print("增强前后类别数量对比")
print("=" * 60)

print(
    f"{'Class':22s}"
    f"{'Before':>10s}"
    f"{'Added':>10s}"
    f"{'After':>10s}"
)

for cid in class_ids:

    print(
        f"{id_to_class[cid]:22s}"
        f"{original_counts[cid]:10d}"
        f"{augmented_counts[cid]:10d}"
        f"{original_counts[cid] + augmented_counts[cid]:10d}"
    )

print("\n增强前后类别分布图保存成功！")

# ==================== 10. 生成增强数据配置 ====================

# 读取原始配置文件
with open(
    DATASET_DIR / "data.yaml",
    "r",
    encoding="utf-8"
) as f:

    yaml_data = yaml.safe_load(f)

# 同时使用原始训练集和增强训练集
yaml_data["train"] = [
    "images/train",
    "images/train_aug"
]

# 验证集保持不变
yaml_data["val"] = "images/val"

# 保存新的配置文件
with open(
    DATASET_DIR / "data_aug.yaml",
    "w",
    encoding="utf-8"
) as f:

    yaml.safe_dump(
        yaml_data,
        f,
        allow_unicode=True,
        sort_keys=False
    )

print("\ndata_aug.yaml生成成功！")

print("\n" + "=" * 50)
print("数据增强实验全部完成！")
print("=" * 50)