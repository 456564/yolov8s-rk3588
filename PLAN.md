# YOLOv8 在 RK3588 板子上的部署计划

## Context

RK3588 板子 (192.168.137.194) 部署 YOLOv8 检测模型。板子三核 NPU (6 TOPS INT8)，推理需用 RKNN 格式。当前项目空，需从零搭建。

## 技术决策

| 选项 | 选择 | 原因 |
|------|------|------|
| 模型 | YOLOv8n **(已确认)** | 轻量，RK3588 INT8 ~90-110 FPS，省 NPU 内存 |
| 权重 | ultralytics 预训练 COCO **(已确认)** | 快速验证 |
| 量化 | INT8 非对称 | 最高吞吐，需校准数据集 |
| 转换环境 | Linux 物理机/VM **(已确认)** | rknn-toolkit2 不支持 Windows |
| 推理 API | Python rknn-toolkit-lite2 | 简单，适合快速验证 |
| 代码模板 | rknn_model_zoo YOLOv8 demo | 官方维护，处理了 letterbox + NMS |

## 流水线

```
YOLOv8n.pt (训练/预训练)
  → ultralytics export ONNX (opset 12)
    → onnxsim 简化图
      → rknn-toolkit2 转 .rknn (INT8 量化，校准200-500图)
        → rknn-toolkit-lite2 板端推理
          → CPU 端 NMS 后处理
```

## 阶段执行

### 阶段 1：建立项目规则

- 创建 `CLAUDE.md`（环境、常用命令、关键坑点）
- 创建 `PROGRESS.md`（路线图、进度追踪）
- 变量/函数名英文，注释中文

### 阶段 2：探测板子环境 [无需同步]

SSH 到板子查：
- OS 版本 (`uname -a`, `/etc/os-release`)
- NPU 驱动 (`dmesg | grep rknpu`)
- rknn_server 状态
- Python + rknn-toolkit-lite2 版本
- `~/yolov8/` 已有内容

> 需用户在终端手动跑 SSH 命令（见下方）

### 阶段 3：准备 PC 端转换环境 [无需同步]

- 安装 rknn-toolkit2 (WSL2 Ubuntu 22.04)
- 下载 ultralytics + 预训练权重
- 导出 ONNX (opset 12) + onnxsim 简化
- 转换 RKNN (INT8 量化，校准 COCO val 子集)
- 模型来源：ModelScope/hf-mirror（国内源优先）

### 阶段 4：板端部署与验证 [需要同步]

- `.rknn` 模型 + 推理脚本 → 板子
- 测试推理 + 性能（FPS、NPU 占用）
- 与 CPU 推理结果对比验证精度

## 关键文件

| 文件 | 说明 |
|------|------|
| `CLAUDE.md` | 待创建，项目稳定层 |
| `PROGRESS.md` | 待创建，动态进度 |
| `.vscode/sftp.json` | 已创建，SFTP 配置 |
| `convert/export_onnx.py` | 待创建，YOLOv8 → ONNX |
| `convert/to_rknn.py` | 待创建，ONNX → RKNN |
| `deploy/yolov8_detect.py` | 待创建，板端推理脚本 |
| `deploy/coco_dataset.txt` | 待创建，校准数据集路径 |

## 关键坑点

1. **ONNX opset**：用 opset 12，不能超 18，否则 RKNN 转换报错
2. **NMS 不跑 NPU**：后处理 NMS 在 CPU，~2-5ms 开销
3. **NPU 内存**：YOLOv8m+ 在 4GB 板可能 OOM，推荐 n/s
4. **rknn-toolkit2 仅 Linux**：PC 端转换必须 WSL2 或 VM
5. **板端驱动版本**：rknpu2 >= 0.9.6，内核 >= 5.10
6. **校准图像质量 > 数量**：用 200-500 张代表性图像即可

## 验证方法

1. 板端 `python3 yolov8_detect.py --image test.jpg` 输出检测框
2. NPU 负载 `cat /sys/kernel/debug/rknpu/load`
3. FPS 达标（n INT8 ~90+, s INT8 ~55+）
4. mAP 下降 < 2% vs FP32（INT8 量化容忍度）
