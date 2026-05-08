# _*_ coding: utf-8 _*_
# YOLOv8n → ONNX 导出脚本（在 Linux PC 运行）
# 依赖: pip3 install ultralytics onnx onnxsim

from ultralytics import YOLO
import onnx
from onnxsim import simplify
import torch

# 下载预训练权重
model = YOLO("yolov8n.pt")

# 导出 ONNX (opset 12, 去掉 NMS)
model.export(
    format="onnx",
    opset=12,
    imgsz=640,
    batch=1,
    simplify=False,
    dynamic=False,
)

onnx_path = "yolov8n.onnx"

# onnxsim 进一步简化模型图
print("simplifying ONNX...")
onnx_model = onnx.load(onnx_path)
onnx_model, check = simplify(onnx_model)
assert check, "ONNX 简化失败"
onnx.save(onnx_model, onnx_path)
print(f"ONNX 导出完成: {onnx_path}")
