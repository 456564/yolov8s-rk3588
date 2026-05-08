# _*_ coding: utf-8 _*_
# ONNX → RKNN FP16 转换脚本
# 依赖: rknn-toolkit2 >= 2.3.0

from rknn.api import RKNN

ONNX_PATH = "yolov8n.onnx"
RKNN_PATH = "yolov8n_fp16.rknn"

rknn = RKNN(verbose=True)

rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform="rk3588",
    optimization_level=3,
)

ret = rknn.load_onnx(model=ONNX_PATH)
if ret != 0:
    print(f"加载 ONNX 失败: {ret}")
    exit(1)

ret = rknn.build(do_quantization=False)
if ret != 0:
    print(f"构建 RKNN 失败: {ret}")
    exit(1)

ret = rknn.export_rknn(RKNN_PATH)
if ret != 0:
    print(f"导出 RKNN 失败: {ret}")
    exit(1)

print(f"FP16 转换完成: {RKNN_PATH}")
rknn.release()
