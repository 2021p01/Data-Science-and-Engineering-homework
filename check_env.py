import sys
import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib
import ultralytics

# 查看基础环境
print("=" * 50)
print("实验环境检查")
print("=" * 50)

print("Python版本：", sys.version)
print("Python解释器：", sys.executable)
print("PyTorch版本：", torch.__version__)
print("Ultralytics版本：", ultralytics.__version__)
print("OpenCV版本：", cv2.__version__)
print("NumPy版本：", np.__version__)
print("Pandas版本：", pd.__version__)
print("Matplotlib版本：", matplotlib.__version__)

# 检查GPU是否可用
print("=" * 50)
print("GPU环境检查")
print("=" * 50)

print("CUDA是否可用：", torch.cuda.is_available())

if torch.cuda.is_available():
    print("显卡名称：", torch.cuda.get_device_name(0))
    print("显卡数量：", torch.cuda.device_count())
    print("CUDA版本：", torch.version.cuda)
    print("训练设备：GPU")
else:
    print("训练设备：CPU")

print("=" * 50)
print("实验环境检查完成！")