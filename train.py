import time
from pathlib import Path

import torch
import yaml

from ultralytics import YOLO

# ==================== 1. 参数配置 ====================

ROOT = Path(__file__).resolve().parent

# 增强后的数据集配置文件
DATA_PATH = ROOT / "dataset" / "data_aug.yaml"

# 预训练模型
MODEL_PATH = ROOT / "yolov8n.pt"

# 训练结果保存目录
RUNS_DIR = ROOT / "runs"

# 训练参数
DEVICE = "cpu"
EPOCHS = 10
BATCH_SIZE = 4
IMAGE_SIZE = 512
LEARNING_RATE = 0.001
SEED = 42

# 是否进行小规模试训练
SMOKE_TEST = False

# ==================== 2. 训练前检查 ====================

def check_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据配置文件：{DATA_PATH}"
        )

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    print("=" * 60)
    print("模型训练前的数据检查")
    print("=" * 60)

    print("数据集路径：", data["path"])
    print("训练集目录：", data["train"])
    print("验证集目录：", data["val"])
    print("类别数量：", data["nc"])
    print("类别名称：", data["names"])

    dataset_dir = Path(data["path"])

    train_dir = dataset_dir / "images" / "train"
    aug_dir = dataset_dir / "images" / "train_aug"
    val_dir = dataset_dir / "images" / "val"

    train_count = len(list(train_dir.glob("*.jpg")))
    aug_count = len(list(aug_dir.glob("*.jpg")))
    val_count = len(list(val_dir.glob("*.jpg")))

    print("\n原始训练图片：", train_count)
    print("增强训练图片：", aug_count)
    print("训练图片总数：", train_count + aug_count)
    print("验证图片数量：", val_count)

    assert train_count == 2082
    assert aug_count == 210
    assert val_count == 518
    assert data["nc"] == 22

    print("\n数据集检查通过！")

# ==================== 3. 加载模型 ====================

def load_model():

    print("\n" + "=" * 60)
    print("加载YOLOv8n预训练模型")
    print("=" * 60)

    model = YOLO(str(MODEL_PATH))

    # 输出模型结构信息
    model.info()

    print("\nPyTorch版本：", torch.__version__)
    print("训练设备：", DEVICE)

    return model

# ==================== 4. 模型训练 ====================

def train_model(model):

    print("\n" + "=" * 60)
    print("开始YOLOv8n模型训练")
    print("=" * 60)

    start_time = time.time()

    # 区分试训练与正式训练
    if SMOKE_TEST:

        epochs = 1
        fraction = 0.1
        run_name = "yolov8n_smoke_test"

        print("当前模式：小规模试训练")

    else:

        epochs = EPOCHS
        fraction = 1.0
        run_name = "yolov8n_aug_cpu"

        print("当前模式：正式训练")

    results = model.train(

        # 数据集配置
        data=str(DATA_PATH),

        # 基础训练参数
        epochs=epochs,
        fraction=fraction,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        # CPU训练参数
        device=DEVICE,
        workers=0,
        amp=False,
        cache=False,

        # 优化器参数
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        momentum=0.937,
        weight_decay=0.0005,

        # 实验控制参数
        seed=SEED,
        deterministic=True,
        patience=10,
        pretrained=True,

        # 关闭主要的在线数据增强
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        # 训练结果保存
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=False,

        # 验证与可视化
        val=True,
        save=True,
        plots=True,
        verbose=True
    )

    end_time = time.time()

    elapsed_time = end_time - start_time

    print("\n" + "=" * 60)
    print("模型训练完成")
    print("=" * 60)

    print(f"训练耗时：{elapsed_time / 60:.2f} 分钟")

    print("训练结果保存目录：",
          model.trainer.save_dir)

    return results
# ==================== 5. 主函数 ====================

def main():

    # 检查数据集
    check_dataset()

    # 加载预训练模型
    model = load_model()

    # 开始训练
    train_model(model)


if __name__ == "__main__":

    main()