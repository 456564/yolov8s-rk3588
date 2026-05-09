# YOLOv8 RK3588 实时人像检测 — 从零开始

适用于 Embedfire LubanCat-5 (RK3588)，USB 摄像头 YUYV 640×480@25fps。

## 0. 环境确认

```bash
# 板子型号
cat /proc/device-tree/model          # Embedfire LubanCat-5

# NPU 驱动
dmesg | grep -i rknpu | head -3

# 摄像头
ls /dev/video*
v4l2-ctl -d /dev/video1 --list-formats-ext 2>/dev/null

# 依赖库
dpkg -l | grep -E "rknn|librga|libopencv"
```

预期: RK3588 + `/dev/video1` YUYV 640×480 + librknnrt + librga2。

## 1. 拉代码

```bash
git clone https://github.com/456564/yolov8-rk3588.git
cd yolov8-rk3588
```

## 2. 模型准备

板端已有 `deploy/yolov8s_int8.rknn` (INT8 量化版 YOLOv8s)。如需自己转换:

```bash
# PC 端 (Linux, 需 rknn-toolkit2)
cd convert
python3 to_rknn.py              # ONNX → FP16 RKNN
# 有 COCO 校准数据集时自动切 INT8 混合量化
```

**坑点**: ONNX opset 必须 12-18，opset 19+ 转换失败。

## 3. 编译

```bash
bash build_yolo.sh
```

编译四个程序:

| 程序 | 用途 |
|------|------|
| `yolov8_stream` | **MJPEG 实时流** — 浏览器看检测画面 |
| `yolov8_full` | 检测到人存图 / 压测 benchmark |
| `yolov8_mt` | 多核纯推理速度测试 |
| `yolov8_cam` | 基础摄像头推理 (图片/基准模式) |

## 4. 运行

### 4.1 MJPEG 实时流 (推荐)

```bash
./yolov8_stream deploy/yolov8s_int8.rknn
```

输出:
```
V4L2 /dev/video1 640x480
NPU: in=1 out=9
MJPEG: http://0.0.0.0:8080/
```

**电脑浏览器打开** `http://192.168.137.191:8080/` 看实时画面。

按 `Ctrl+C` 停止。

### 4.2 检测到人自动存图

```bash
./yolov8_full deploy/yolov8s_int8.rknn
# 图存到 /tmp/yolo_detect/frame_XXXXXX.jpg
```

### 4.3 压测 NPU 上限

```bash
# 纯推理, 200 帧
./yolov8_mt deploy/yolov8s_int8.rknn 200

# 全流水线压测 (无限循环, Ctrl+C 停止)
./yolov8_full deploy/yolov8s_int8.rknn bench
```

### 4.4 视频文件模式

```bash
# 需要 OpenCV 头文件 (参照 README.md 依赖章节)
./yolov8_full deploy/yolov8s_int8.rknn video /path/to/test.mp4
```

## 5. 参数调整

编辑 `yolov8_stream.cpp` 顶部:

```cpp
const float CONF_THRES = 0.5f;   // 置信度阈值: 0.25(检出多) ~ 0.7(只检出高置信度)
const float IOU_THRES  = 0.3f;   // NMS 去重阈值: 0.2(激进合并) ~ 0.5(保守)
```

改完后重新编译: `bash build_yolo.sh`。

## 6. 画面解读

MJPEG 流画面上叠加:

```
       FPS:24                          ← 实时帧率 (左上角白字)
              ┌─────────────┐
              │ person 0.94 │          ← 标签 + 置信度 (绿色)
   ┼  (原点)  │     ╋+10,-50│          ← 红点=中心, 红字=相对画面中心的偏移(px)
              └─────────────┘
```

- **白十字** = 画面中心原点 (无人机瞄准参考)
- **绿框** = 检测到的人
- **红点 + 偏移坐标** = 无人机知道 "目标在右下方 10px, 上方 50px"

## 7. 流水线详解

```
V4L2 采集 (YUYV, 25fps, 640×480, 2 buffer)
  ↓  ~1ms
YUYV → RGB 解码 (CPU, ITU-R BT.601)
  ↓  ~1ms
letterbox 填充 640×640 (上下灰边)
  ↓
rknn_inputs_set → rknn_run (NPU 单核, ~33ms)
  ↓  ~3ms (9 tensor DMA)
后处理: DFL softmax 解码 (64ch → 4×16 expf → 4坐标)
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

总延迟 ~40ms/帧，帧率 ~24 FPS。NPU 推理占 80% 耗时。

**关键设计**:
- JPEG 编码和网络发送在独立线程 — 浏览器卡不阻塞推理
- `MSG_DONTWAIT` 非阻塞 send — 客户端慢则丢帧不发
- 每帧 `rknn_inputs_set` — 确保 NPU 读到最新输入

## 8. YOLOv8 INT8 输解读

板端模型输出 9 个 tensor (type=2 即 INT8):

| 索引 | 形状 | 含义 |
|------|------|------|
| 0,3,6 | [1,64,80×80/40×40/20×20] | DFL bbox 分布 (16reg×4=64ch) |
| 1,4,7 | [1,80,80×80/40×40/20×20] | 类别分数 (80 COCO classes) |
| 2,5,8 | [1,1,80×80/40×40/20×20] | 未使用 |

```cpp
// DFL 解码: 64ch → 4 个距离 (left, top, right, bottom)
// 每组 16 个值做 softmax 取期望 → [0, 15] 连续值
// 乘以 stride → 像素距离
// 再加 anchor 坐标 → 得到框的 (x1, y1, x2, y2)

// 关键: output 数据是 INT8 (type=2), 但设置 want_float=1 自动转 float32
// need_sigmoid = (type != 2) → INT8 已融合 sigmoid, 不需要手动加
```

## 9. 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 检测不到人 | 没人/阈值太高 | 降低 `CONF_THRES` 到 0.25 |
| 同一人多个框 | NMS 不够激进 | 降低 `IOU_THRES` 到 0.3 以下 |
| 框位置不准 | DFL 解码用 argmax 近似 | 已改为 softmax 精确解码 |
| FPS 逐渐下降 | 网络/客户端卡 | send 线程自动丢帧, 不阻塞推理 |
| 输出全 0 | `rknn_inputs_set` 只在 init 调了一次 | 每帧推理前重调 |
| 画面延迟大 | SSH X11 转发 900KB/帧 | 改用 MJPEG HTTP (几十 KB/帧) |
| 编译报 `rknn_api.h` 缺 | 没找到 RKNN SDK | 检查 `/home/cat/rknn-toolkit2/` 路径 |
| 编译报 `rga/RgaApi.h` 缺 | librga-dev 没装 | `sudo apt install librga-dev` |
| YUYV 变 MJPEG | 摄像头不支持 YUYV | 代码自动回退 MJPEG + stbi 解码 |

## 10. 性能数据 (YOLOv8s INT8 640×640)

| 模式 | 单核 | 三核合计 | 瓶颈 |
|------|------|----------|------|
| 纯推理 (`rknn_run` only) | 30.6 FPS | 89.5 FPS | NPU 算力 |
| 含 outputs_get (9 tensor DMA) | 27.7 FPS | 79.7 FPS | DMA 带宽 |
| 全流水线 (pre+infer+post) | 27 FPS | ~81 FPS | NPU |
| 全流水线 + MJPEG 推流 | ~24 FPS | — | JPEG 编码 |
| 摄像头瓶颈 | 25 FPS | 25 FPS | USB 摄像头 |

**到 140 FPS 的路径**:
- YOLOv8n INT8: 3× 推理速度 → ~210 FPS (需调通 v8n 转换)
- 降分辨率 480×480: 2× 推理速度 → ~150 FPS
- 换 CSI 摄像头: 120 FPS 输入 → 配合三核达到 120+ FPS

## 11. COCO 类别索引

| ID | 类别 | ID | 类别 | ID | 类别 |
|----|------|----|------|----|------|
| **0** | **person** | 1 | bicycle | 2 | car |
| 3 | motorcycle | 5 | bus | 7 | truck |
| 15 | bird | 16 | cat | 17 | dog |

代码里只画 person (cls==0)，改成其他类别编辑 `yolov8_stream.cpp` 中 `if(d.cls!=0)continue;`。
