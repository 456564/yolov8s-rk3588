# CLAUDE.md — YOLOv8 RK3588 部署项目

## 项目概述

将 YOLOv8n 目标检测模型部署到 RK3588 板端 NPU 推理。
流水线：YOLOv8n.pt → ONNX (opset 12) → RKNN (INT8) → 板端推理

## 环境

### 板端 (RK3588)
- IP: YOUR_BOARD_IP
- 用户: YOUR_USERNAME
- 远程路径: /home/YOUR_USERNAME/yolov8/
- 同步: VS Code SFTP 扩展 (配置见 .vscode/sftp.json)

### PC 端
- 项目路径: D:\download\code\yolov8-rk3588
- 模型转换: Linux VM (rknn-toolkit2 不支持 Windows)

## 协作规则

- 变量/函数名英文，注释中文
- 板子操作前标 `[需要同步]` / `[无需同步]`，说明原因
- 大文件优先国内源 (ModelScope、hf-mirror、清华镜像)
- 只读当前项目目录，不碰无关目录

## 常用命令

### VS Code SFTP 同步
```bash
# VS Code 命令面板 (Ctrl+Shift+P):
# SFTP: Sync Local -> Remote  — 上传到板子
# SFTP: Sync Remote -> Local — 从板子下载
# SFTP: List All             — 列出所有配置
```

### 板端操作
```bash
# SSH 登录 (在终端手动输入密码)
ssh YOUR_USERNAME@YOUR_BOARD_IP

# 查看 NPU 驱动
dmesg | grep -i rknpu

# 查看 NPU 负载
cat /sys/kernel/debug/rknpu/load

# 检查 rknn-toolkit-lite2 版本
python3 -c "import rknnlite; print(rknnlite.__version__)"
```

## 关键坑点

1. ONNX opset 必须 12-18，opset 19+ 会导致 RKNN 转换失败
2. NMS 后处理在 CPU 端执行，不跑 NPU，~2-5ms 开销
3. rknn-toolkit2 仅支持 Linux，PC 端转换需用 Linux VM 或 WSL2
4. NPU 内存有限，YOLOv8m+ 在 4GB 板可能 OOM
5. 板端 rknpu2 驱动需 >= 0.9.6，内核 >= 5.10
6. INT8 量化校准数据集质量比数量重要，200-500 张代表性图像即可
