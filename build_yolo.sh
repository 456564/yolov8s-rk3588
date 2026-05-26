#!/bin/bash
set -e; cd /home/cat/yolov8
CXX="g++ -std=c++17 -O2"
INC="-I/home/cat/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include"
INC="$INC -I/home/cat/yolov8/rknn_model_zoo/libs/common/stb"
LIB="-L/home/cat/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/aarch64 -lrknnrt -lpthread -lm"

$CXX -o yolov8_cam yolov8_cam.cpp $INC $LIB && echo "OK: yolov8_cam"
$CXX -o yolov8_mt yolov8_mt.cpp $INC $LIB && echo "OK: yolov8_mt"
$CXX -o yolov8_stream yolov8_stream.cpp $INC $LIB -ldl && echo "OK: yolov8_stream (mjpeg)"
INC2="$INC -I/home/cat/yolov8"
LIB2="$LIB -ldl -lrga"
if [ -d /home/cat/yolov8/3rd/opencv ]; then
    INC2="$INC2 -I/home/cat/yolov8/3rd/opencv -DUSE_OPENCV"
    LIB2="$LIB2 -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_videoio"
fi
$CXX -o yolov8_full yolov8_full.cpp $INC2 $LIB2 && echo "OK: yolov8_full"
$CXX -o yolov8_stream_best yolov8_stream_best.cpp $INC $LIB -ldl && echo "OK: yolov8_stream_best (best.onnx)"
