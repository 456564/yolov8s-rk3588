# YOLOv8s RK3588 人像检测

无人机场景实时人像检测，RK3588 三核 NPU 推理。

## 硬件

- **板子**: Embedfire LubanCat-5 (RK3588, 8GB)
- **摄像头**: USB YUYV 640×480@25fps
- **NPU**: 3 核 @ 1GHz, 6 TOPS INT8

## 模型

| 模型 | 输入 | 推理/核 | 三核合计 | 状态 |
|------|------|---------|----------|------|
| YOLOv8s INT8 | 640×640 | 27 FPS | ~81 FPS | 在用 |
| YOLOv8n INT8 | 640×640 | 待测 | ~210 FPS | 未调通 |

## 编译运行

```bash
# 编译全部
bash build_yolo.sh

# MJPEG 实时流 — 浏览器查看
./yolov8_stream deploy/yolov8s_int8.rknn
# → http://板子IP:8080/

# 检测到人存图
./yolov8_full deploy/yolov8s_int8.rknn
# → /tmp/yolo_detect/frame_XXXXXX.jpg

# 压测基准
./yolov8_full deploy/yolov8s_int8.rknn bench
```

## MJPEG 显示内容

- 白色十字: 画面中心原点
- 绿色框 + `person 0.94`: 检测框和置信度
- 红色点 + `+100,-50`: 目标中心相对画面中心的像素偏移
- 左上角 `FPS:24`: 实时帧率

## 流水线

```
V4L2(YUYV) → YUYV→RGB → letterbox 640×640 → rknn_run(NPU) → DFL softmax → NMS → JPEG → HTTP MJPEG
```

## 依赖 (板上)

```bash
# 运行时
rknn-toolkit2/rknpu2 (RKNN driver)
librga2              (RGA 硬件加速)
libopencv-*4.5d      (视频文件模式可选)

# 头文件
sudo cp -r /usr/include/rga/RgaApi.h .   # RGA
# OpenCV 头文件: apt download libopencv-*-dev → dpkg-deb -x → cp 到 3rd/opencv/
```

## 文件结构

```
.
├── yolov8_stream.cpp   # MJPEG HTTP 实时流 (主要)
├── yolov8_full.cpp     # 检测存图 + bench 压测
├── yolov8_cam.cpp      # 基础摄像头推理
├── yolov8_mt.cpp       # 三核纯推理基准
├── build_yolo.sh       # 一键编译
├── stb_image.h         # 图像编解码 (头文件直嵌)
├── convert/            # ONNX→RKNN 转换脚本
│   ├── to_rknn.py      #   混合量化
│   └── strip_sigmoid.py#   Sigmoid 剥离
└── deploy/             # 板端脚本 + 模型
    ├── yolov8_detect.py#   Python 参考实现
    └── *.rknn          #   模型文件 (gitignore)
```

## 参数调整

`yolov8_stream.cpp` 顶部:

```cpp
const float CONF_THRES = 0.5f;   // 置信度阈值 (降低→检出更多)
const float IOU_THRES  = 0.3f;   // NMS 合并阈值 (降低→合并更激进)
```

## 许可

MIT
