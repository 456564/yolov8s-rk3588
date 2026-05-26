# YOLOv8 RK3588 实时目标检测

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-RK3588-brightgreen)]()
[![NPU](https://img.shields.io/badge/NPU-6TOPS%20INT8-blue)]()

将 YOLOv8 部署到 **RK3588 板端 NPU** 的完整方案，含 USB 摄像头实时 MJPEG 推流。无人机/机器人场景即插即用。

---

## 特性

- **NPU 硬件加速** — 三核 NPU (6 TOPS INT8)，推理仅 ~33ms/帧（单核）
- **MJPEG HTTP 推流** — 浏览器直接查看检测画面，无需 X11/HDMI
- **多程序形态** — 实时流 / 检测存图 / 纯推理压测 / 基础摄像头
- **INT8 量化支持** — 含 ONNX→RKNN 转换脚本 + 校准流程
- **模型无关** — 支持 YOLOv8n/s/m/l/x，只需改参数重编

---

## 硬件要求

| 组件 | 规格 |
|------|------|
| 板子 | RK3588 系列（LubanCat-5 / Rock 5B / Orange Pi 5 等） |
| 内存 | ≥ 4GB（推荐 8GB） |
| NPU | 三核 @ 1GHz, 6 TOPS INT8 |
| 摄像头 | USB 摄像头 YUYV 格式（可选 CSI） |
| 存储 | ≥ 1GB 可用空间 |

## 软件依赖

**板端运行时：**

```bash
# RKNN 驱动（rknpu2 ≥ 0.9.6, 内核 ≥ 5.10）
# rknn-toolkit-lite2 (推理 API)
sudo apt install librga-dev        # RGA 硬件加速（可选）
```

**PC 端模型转换（Linux 环境）：**

```bash
# rknn-toolkit2 — 仅支持 Linux (WSL2/VM/物理机)
# 用于 ONNX → RKNN 转换 + INT8 量化
```

---

## 快速开始

### 1. 获取代码

```bash
git clone https://github.com/YOUR_USERNAME/yolov8-rk3588.git
cd yolov8-rk3588
```

### 2. 准备模型

板端模型为 `.rknn` 格式。提供两种方式：

**方式 A：使用已有 RKNN 模型**

将 `.rknn` 文件放入 `deploy/` 目录。

**方式 B：自己转换（PC Linux 环境）**

```bash
cd convert
# 1. YOLOv8 PyTorch → ONNX (opset 12)
python3 export_onnx.py --weights yolov8s.pt

# 2. ONNX → RKNN (INT8 混合量化)
python3 to_rknn.py --model yolov8s.onnx --quantize int8
```

> ⚠️ ONNX opset 必须 12~18，opset 19+ 会导致 RKNN 转换失败

### 3. 编译

```bash
# 修改 build_yolo.sh 中的路径为你的 RKNN SDK 路径
# 然后执行：
bash build_yolo.sh
```

编译产物：

| 程序 | 用途 |
|------|------|
| `yolov8_stream` | **MJPEG 实时流** — 浏览器查看检测画面 |
| `yolov8_full` | 检测存图 / benchmark 压测 |
| `yolov8_mt` | 多核纯推理速度测试 |
| `yolov8_cam` | 基础摄像头推理 |

### 4. 运行

```bash
# MJPEG 实时流（推荐）
./yolov8_stream deploy/yolov8s_int8.rknn
# → http://YOUR_BOARD_IP:8080/  浏览器打开

# 检测到人自动存图
./yolov8_full deploy/yolov8s_int8.rknn

# 纯推理压测（200帧）
./yolov8_mt deploy/yolov8s_int8.rknn 200

# 全流水线无限压测
./yolov8_full deploy/yolov8s_int8.rknn bench
```

---

## 性能数据

### YOLOv8s INT8 640×640（单核 NPU）

| 模式 | FPS | 瓶颈 |
|------|-----|------|
| 纯推理 `rknn_run` | 30.6 | NPU 算力 |
| 含 outputs_get（9 tensor DMA） | 27.7 | DMA 带宽 |
| 全流水线（预处理+推理+后处理）| ~27 | NPU |
| 全流水线 + MJPEG 推流 | **~24** | JPEG 编码 |
| 摄像头采集上限 | **25** | USB 摄像头 |

### YOLOv8s INT8 三核合计

| 模式 | FPS |
|------|-----|
| 纯推理（3 核并行）| 89.5 |
| 含 outputs_get | 79.7 |

### 150+ FPS 升级路径

| 方案 | 预期 FPS |
|------|----------|
| YOLOv8n INT8（更轻量）| ~210 |
| 降分辨率至 480×480 | ~150 |
| 换 CSI 摄像头（120fps 输入）| 配合三核达 120+ |

---

## 流水线架构

```
V4L2 采集 (YUYV, 25fps, 640×480, 2 buffer)
  ↓  ~1ms
YUYV → RGB 解码 (CPU, ITU-R BT.601)
  ↓  ~1ms
letterbox 填充 640×640（上下灰边）
  ↓
rknn_inputs_set → rknn_run (NPU 单核, ~33ms)
  ↓  ~3ms (9 tensor DMA)
DFL softmax 解码 (64ch → 4×16 expf → 4 坐标)
  ↓  ~1ms
NMS 去重 (IoU ≥ 阈值则合并)
  ↓  ~0.5ms
画框 + 标签 + 坐标 + FPS 叠加
  ↓
JPEG 编码 (stb_image, ~5ms, 独立线程)
  ↓
HTTP MJPEG 推流 (MSG_DONTWAIT 非阻塞, 独立线程)
  ↓
浏览器实时显示
```

**关键设计：**

- JPEG 编码 + 网络发送在独立线程 — 浏览器卡顿不阻塞推理
- `MSG_DONTWAIT` 非阻塞 send — 客户端慢则丢帧不发
- 每帧调用 `rknn_inputs_set` — 确保 NPU 读到最新输入

---

## 项目结构

```
.
├── yolov8_stream.cpp       # MJPEG HTTP 实时流（主程序）
├── yolov8_full.cpp         # 检测存图 + bench 压测
├── yolov8_cam.cpp          # 基础摄像头推理
├── yolov8_mt.cpp           # 三核纯推理基准
├── build_yolo.sh           # 一键编译脚本
├── stb_image.h             # 图像 JPEG 编解码（头文件直嵌）
│
├── convert/                # PC 端模型转换
│   ├── export_onnx.py      #   YOLOv8 → ONNX 导出
│   ├── to_rknn.py          #   ONNX → RKNN 转换（INT8/FP16）
│   └── strip_sigmoid.py    #   Sigmoid 剥离（INT8 优化）
│
├── deploy/                 # 板端部署
│   ├── yolov8_detect.py    #   Python 参考推理脚本
│   └── check_*.py          #   模型诊断工具
│
├── control/                # 舵机/电机/IMU 控制（选配）
│
├── TUTORIAL.md             # 从零开始教程
├── PLAN.md                 # 部署计划与决策记录
├── PROGRESS.md             # 开发进度追踪
│
└── 3rd/opencv/             # OpenCV 头文件（板端交叉编译用）
```

---

## 参数调优

编辑 `yolov8_stream.cpp` 顶端：

```cpp
const float CONF_THRES = 0.5f;   // 置信度阈值: 0.25(多检出) ~ 0.7(高精度)
const float IOU_THRES  = 0.3f;   // NMS 去重阈值: 0.2(激进合并) ~ 0.5(保守)
const int   NUM_CLASSES = 80;    // COCO 类别数（自定义模型需改）
```

改完后重新编译：

```bash
bash build_yolo.sh
```

---

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 检测不到人 | 阈值太高 / 无目标 | 降低 `CONF_THRES` 至 0.25 |
| 同一人多个框 | NMS 太宽松 | 降低 `IOU_THRES` |
| FPS 逐渐下降 | 网络发送阻塞 | 自动丢帧，不阻塞推理 |
| 输出全 0 | `rknn_inputs_set` 只调了一次 | 每帧推理前重调 |
| 编译缺 `rknn_api.h` | RKNN SDK 路径不对 | 检查 `build_yolo.sh` 中的 `-I` 路径 |
| ONNX 转换报错 | opset 版本不对 | 使用 opset 12~18 |

---

## 参考项目

- [rknn_model_zoo](https://github.com/rockchip-linux/rknn_model_zoo) — Rockchip 官方 RKNN 示例
- [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) — YOLOv8 官方实现

## 许可

[MIT](LICENSE)
