# _*_ coding: utf-8 _*_
# 校准数据集采集 — 摄像头抓帧存图
# 用法: python3 capture_calib.py [帧数默认200]

import cv2
import os
import sys

OUT_DIR = "calib_images"
NUM_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 200

os.makedirs(OUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(1)  # /dev/video1
if not cap.isOpened():
    cap.open(0)

ret, frame = cap.read()
if not ret:
    print("无法读取摄像头")
    sys.exit(1)

print(f"采集 {NUM_FRAMES} 帧到 {OUT_DIR}/, 按 'q' 跳过当前帧, ESC 退出")

count = 0
while count < NUM_FRAMES:
    ret, frame = cap.read()
    if not ret:
        continue

    cv2.imshow("capture", frame)
    key = cv2.waitKey(30) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('q'):
        continue

    path = os.path.join(OUT_DIR, f"calib_{count:04d}.jpg")
    cv2.imwrite(path, frame)
    count += 1
    print(f"\r[{count}/{NUM_FRAMES}]", end="", flush=True)

cap.release()
cv2.destroyAllWindows()

# 生成数据集列表
with open("coco_dataset.txt", "w") as f:
    for i in range(count):
        f.write(f"{OUT_DIR}/calib_{i:04d}.jpg\n")

print(f"\n完成, 共 {count} 帧 → coco_dataset.txt")
