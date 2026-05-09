# _*_ coding: utf-8 _*_
# ONNX → RKNN 混合量化 (检测头 FP16 + 骨干 INT8)
# 依赖: rknn-toolkit2 >= 2.3.0

import os, sys, glob
from rknn.api import RKNN

ONNX_PATH = "yolov8n.onnx"
CALIB_FILE = "coco_dataset.txt"

use_int8 = os.path.exists(CALIB_FILE)
suffix = "int8" if use_int8 else "fp16"
RKNN_PATH = f"yolov8n_{suffix}.rknn"

if not use_int8:
    print("无校准数据集, 用 FP16 模式")
    rknn = RKNN(verbose=True)
    rknn.config(mean_values=[[0,0,0]], std_values=[[255,255,255]],
                target_platform="rk3588", optimization_level=3)
    rknn.load_onnx(model=ONNX_PATH)
    rknn.build(do_quantization=False)
    rknn.export_rknn(RKNN_PATH)
    print(f"完成: {RKNN_PATH}")
    rknn.release()
    exit(0)

rknn = RKNN(verbose=True)

rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform="rk3588",
    optimization_level=3,
    quantized_dtype="asymmetric_quantized-8",
)

ret = rknn.load_onnx(model=ONNX_PATH)
if ret != 0:
    print(f"加载 ONNX 失败: {ret}"); exit(1)

# Step 1: 生成量化建议文件
ret = rknn.hybrid_quantization_step1(dataset=CALIB_FILE)
if ret != 0:
    print(f"hybrid step1 失败: {ret}"); exit(1)

# 找到生成的文件 (去 .onnx 后缀)
base = os.path.splitext(ONNX_PATH)[0]  # "yolov8n"
model_file = f"{base}.model"
data_file = f"{base}.data"
cfg_file = f"{base}.quantization.cfg"

for f in [model_file, data_file, cfg_file]:
    if not os.path.exists(f):
        print(f"未找到: {f}"); exit(1)

print(f"model={model_file}, data={data_file}, cfg={cfg_file}")

# Step 2: 混合量化构建
ret = rknn.hybrid_quantization_step2(
    model_input=model_file,
    data_input=data_file,
    model_quantization_cfg=cfg_file,
)
if ret != 0:
    print(f"hybrid step2 失败: {ret}"); exit(1)

# 导出
ret = rknn.export_rknn(RKNN_PATH)
if ret != 0:
    print(f"导出失败: {ret}"); exit(1)

print(f"混合量化完成: {RKNN_PATH}")
rknn.release()
