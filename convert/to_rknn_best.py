# _*_ coding: utf-8 _*_
# best.onnx → best.rknn 转换 (FP16 / INT8 混合量化)
# 用法: python to_rknn_best.py          → FP16
#       python to_rknn_best.py --int8   → INT8 混合量化
# 依赖: rknn-toolkit2 >= 2.3.0, Linux

import os, sys, argparse
from rknn.api import RKNN

ONNX_PATH = "best.onnx"
CALIB_FILE = "coco_dataset.txt"  # 与 best.onnx 同级

parser = argparse.ArgumentParser()
parser.add_argument("--int8", action="store_true", help="INT8 混合量化 (需 coco_dataset.txt)")
args = parser.parse_args()

use_int8 = args.int8 and os.path.exists(CALIB_FILE)
suffix = "int8" if use_int8 else "fp16"
RKNN_PATH = f"best_{suffix}.rknn"

if not use_int8:
    print(f"无 --int8 或校准数据集, 用 FP16 模式 → {RKNN_PATH}")
    rknn = RKNN(verbose=True)
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                target_platform="rk3588", optimization_level=3)
    ret = rknn.load_onnx(model=ONNX_PATH)
    if ret != 0:
        print(f"load_onnx 失败: {ret}"); exit(1)
    rknn.build(do_quantization=False)
    rknn.export_rknn(RKNN_PATH)
    print(f"FP16 完成: {RKNN_PATH}")
    rknn.release()
    exit(0)

# INT8 混合量化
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
    print(f"load_onnx 失败: {ret}"); exit(1)

ret = rknn.hybrid_quantization_step1(dataset=CALIB_FILE)
if ret != 0:
    print(f"hybrid step1 失败: {ret}"); exit(1)

base = os.path.splitext(ONNX_PATH)[0]
for f in [f"{base}.model", f"{base}.data", f"{base}.quantization.cfg"]:
    if not os.path.exists(f):
        print(f"缺失: {f}"); exit(1)

ret = rknn.hybrid_quantization_step2(
    model_input=f"{base}.model",
    data_input=f"{base}.data",
    model_quantization_cfg=f"{base}.quantization.cfg",
)
if ret != 0:
    print(f"hybrid step2 失败: {ret}"); exit(1)

ret = rknn.export_rknn(RKNN_PATH)
if ret != 0:
    print(f"导出失败: {ret}"); exit(1)

print(f"INT8 混合量化完成: {RKNN_PATH}")
rknn.release()
