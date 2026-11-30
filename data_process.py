import json
import random
import shutil
import yaml

from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image

# ==================== 1. 路径配置 ====================

ROOT = Path(__file__).resolve().parent

# 原始训练图片目录
TRAIN_DIR = ROOT / "train_dataset" / "train_images"

# 清洗后的标注文件
JSON_PATH = ROOT / "processed_data" / "cleaned_train.json"

# 类别映射文件
CLASS_PATH = ROOT / "processed_data" / "class_mapping.json"

# YOLO格式数据集保存目录
DATASET_DIR = ROOT / "dataset"

# 随机种子
SEED = 42

# 验证集比例
VAL_RATIO = 0.2

# ==================== 2. 读取清洗数据 ====================

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]

# 读取类别映射
with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_to_id = json.load(f)

# 按图片名称对标注进行分组
image_annotations = defaultdict(list)

for item in annotations:

    filename = Path(
        item["filename"].replace("\\", "/")
    ).name

    image_annotations[filename].append(item)

print("=" * 50)
print("清洗后数据读取")
print("=" * 50)

print("有效标注数量：", len(annotations))
print("有效标注图片数量：", len(image_annotations))
print("类别数量：", len(class_to_id))

print("\n00002.jpg的目标数量：",
      len(image_annotations["00002.jpg"]))

# ==================== 3. 坐标格式转换 ====================

def convert_to_yolo(box, image_width, image_height):

    xmin = box["xmin"]
    ymin = box["ymin"]
    xmax = box["xmax"]
    ymax = box["ymax"]

    # 计算中心点坐标
    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2

    # 计算矩形框宽度和高度
    box_width = xmax - xmin
    box_height = ymax - ymin

    # 坐标归一化
    x_center /= image_width
    y_center /= image_height

    box_width /= image_width
    box_height /= image_height

    return x_center, y_center, box_width, box_height


# 测试转换函数
sample = annotations[0]

result = convert_to_yolo(
    sample["box"],
    1280,
    720
)

print("\n原始坐标：", sample["box"])

print("YOLO格式坐标：",
      [round(v, 6) for v in result])

# ==================== 4. 数据集划分 ====================

image_names = sorted(image_annotations.keys())

# 按连续图片编号进行分组
groups = defaultdict(list)

for filename in image_names:

    image_id = int(Path(filename).stem)

    group_id = (image_id - 1) // 50

    groups[group_id].append(filename)

# 获取所有分组编号
group_ids = sorted(groups.keys())

# 固定随机种子，保证实验可复现
random.seed(SEED)

random.shuffle(group_ids)

# 划分训练组和验证组
val_group_count = round(len(group_ids) * VAL_RATIO)

val_groups = group_ids[:val_group_count]
train_groups = group_ids[val_group_count:]

# 获取训练集图片
train_files = [
    filename
    for group_id in train_groups
    for filename in groups[group_id]
]

# 获取验证集图片
val_files = [
    filename
    for group_id in val_groups
    for filename in groups[group_id]
]

# 检查图片是否重复
assert not set(train_files) & set(val_files)

print("\n" + "=" * 50)
print("数据集划分结果")
print("=" * 50)

print("图片分组总数：", len(group_ids))
print("训练集图片数量：", len(train_files))
print("验证集图片数量：", len(val_files))

print(
    f"训练集比例："
    f"{len(train_files) / len(image_names):.2%}"
)

print(
    f"验证集比例："
    f"{len(val_files) / len(image_names):.2%}"
)

# ==================== 5. 创建数据集目录 ====================

for split in ["train", "val"]:

    (DATASET_DIR / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (DATASET_DIR / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )

print("\nYOLO数据集目录创建成功！")

# ==================== 6. 生成YOLO标签 ====================

def save_dataset(file_list, split):

    image_count = 0
    object_count = 0

    for filename in file_list:

        # 原始图片路径
        source_path = TRAIN_DIR / filename

        # 目标图片路径
        target_path = (
            DATASET_DIR / "images" / split / filename
        )

        # 获取原始图片尺寸
        with Image.open(source_path) as img:
            image_width, image_height = img.size

        # 复制图片
        shutil.copy2(source_path, target_path)

        # 获取图片对应的所有标注
        objects = image_annotations[filename]

        # 生成对应txt文件名称
        label_name = Path(filename).stem + ".txt"

        label_path = (
            DATASET_DIR / "labels" / split / label_name
        )

        with open(label_path, "w", encoding="utf-8") as f:

            for item in objects:

                # 获取类别编号
                class_id = class_to_id[item["label"]]

                # 转换坐标
                x, y, w, h = convert_to_yolo(
                    item["box"],
                    image_width,
                    image_height
                )

                # 检查归一化坐标是否合法
                assert 0 <= x <= 1
                assert 0 <= y <= 1
                assert 0 < w <= 1
                assert 0 < h <= 1

                # 写入YOLO格式标签
                line = (
                    f"{class_id} "
                    f"{x:.8f} "
                    f"{y:.8f} "
                    f"{w:.8f} "
                    f"{h:.8f}\n"
                )

                f.write(line)

                object_count += 1

        image_count += 1

    print(f"{split}图片数量：{image_count}")
    print(f"{split}目标数量：{object_count}")


# 生成训练集
save_dataset(train_files, "train")

# 生成验证集
save_dataset(val_files, "val")

print("\nYOLO格式转换完成！")


# ==================== 7. 类别分布检查 ====================

def count_classes(file_list):

    counts = Counter()

    for filename in file_list:

        for item in image_annotations[filename]:

            counts[item["label"]] += 1

    return counts


train_counts = count_classes(train_files)
val_counts = count_classes(val_files)

print("\n" + "=" * 50)
print("训练集与验证集类别分布")
print("=" * 50)

print(f"{'Class':22s}{'Train':>10s}{'Val':>10s}")

for name in class_to_id:

    print(
        f"{name:22s}"
        f"{train_counts[name]:10d}"
        f"{val_counts[name]:10d}"
    )

# 检查训练集是否缺少类别
for name in class_to_id:

    if train_counts[name] == 0:
        print(f"警告：训练集缺少类别 {name}")

    if val_counts[name] == 0:
        print(f"警告：验证集缺少类别 {name}")

print("\n训练集目标总数：", sum(train_counts.values()))
print("验证集目标总数：", sum(val_counts.values()))

assert (
    sum(train_counts.values()) + sum(val_counts.values())
    == len(annotations)
)

# ==================== 8. 生成data.yaml ====================

# 按照类别编号排列类别名称
class_names = [
    name
    for name, class_id in sorted(
        class_to_id.items(),
        key=lambda item: item[1]
    )
]

# 数据集配置
yaml_data = {
    "path": DATASET_DIR.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "nc": len(class_names),
    "names": class_names
}

yaml_path = DATASET_DIR / "data.yaml"

# 保存yaml文件
with open(yaml_path, "w", encoding="utf-8") as f:

    yaml.safe_dump(
        yaml_data,
        f,
        allow_unicode=True,
        sort_keys=False
    )

print("\ndata.yaml生成成功！")
print("配置文件路径：", yaml_path)

print("\n" + "=" * 50)
print("数据集预处理完成！")
print("=" * 50)