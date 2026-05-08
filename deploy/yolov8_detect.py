# _*_ coding: utf-8 _*_
# YOLOv8n RKNN 板端推理脚本（在 RK3588 板子运行）
# 依赖: rknn-toolkit-lite2, numpy, opencv-python

import cv2
import numpy as np
from rknnlite.api import RKNNLite
import sys
import time
import threading

# 只检测人，标签只保留 person
CLASSES = ["person"]

# COCO 类索引
PERSON_CLS = 0  # person 类 ID

TARGET_CLASSES = [PERSON_CLS]  # 只检人，需要多类时加进来

MODEL_PATH = "yolov8n_fp16.rknn"
IMG_SIZE = 640
CONF_THRES = 0.51
IOU_THRES = 0.45


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    """重塑图像为 letterbox 格式，保持宽高比"""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * r), int(w * r)
    dh, dw = (new_shape - new_h) // 2, (new_shape - new_w) // 2
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, dh, new_shape - new_h - dh,
                             dw, new_shape - new_w - dw,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def postprocess(outputs, r, offset, conf_thres=0.25, iou_thres=0.45):
    """YOLOv8 后处理: 解码 + NMS（向量化）"""
    pred = outputs[0]
    if pred.ndim == 4:
        pred = pred[0]
    if pred.shape[0] != 84:
        pred = pred.reshape(84, -1)
    pred = pred.T  # (8400, 84)

    boxes = pred[:, :4]
    # FP16 模型: 只算目标类的 sigmoid
    raw_cls = pred[:, 4:][:, TARGET_CLASSES]  # (8400, N) 目标类原始值
    target_scores = 1.0 / (1.0 + np.exp(-raw_cls))  # sigmoid
    max_scores = target_scores.max(axis=1)  # (8400,)
    keep = max_scores > conf_thres

    if keep.sum() == 0:
        return []

    boxes = boxes[keep]  # (M, 4)
    target_scores = target_scores[keep]  # (M, N)

    # 向量化解码
    dw, dh = offset
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = ((cx - w / 2) - dw) / r
    y1 = ((cy - h / 2) - dh) / r
    x2 = ((cx + w / 2) - dw) / r
    y2 = ((cy + h / 2) - dh) / r

    # 每格取最高分目标类
    best_idx = target_scores.argmax(axis=1)
    best_score = target_scores[np.arange(len(target_scores)), best_idx]
    keep2 = best_score > conf_thres
    if keep2.sum() == 0:
        return []

    result = np.column_stack([
        x1[keep2], y1[keep2], x2[keep2], y2[keep2],
        best_score[keep2],
        [TARGET_CLASSES[i] for i in best_idx[keep2]],
    ])

    # NMS
    keep = cv2.dnn.NMSBoxes(
        result[:, :4].tolist(),
        result[:, 4].tolist(),
        conf_thres,
        iou_thres,
    )
    if len(keep) > 0:
        return result[keep.flatten()]
    return []


def draw_detections(img, dets):
    for det in dets:
        x1, y1, x2, y2, score, cls_id = det
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        label = f"{CLASSES[int(cls_id)]}: {score:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


class V4L2Capture:
    """V4L2 直接采集 + 后台线程，推理和抓帧并行"""

    def __init__(self, dev_id):
        self.cap = cv2.VideoCapture(dev_id, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC,
                     cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError(f"无法读取 /dev/video{dev_id}")
        self.frame = frame
        self.lock = threading.Lock()
        self.running = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy()

    def release(self):
        self.running = False
        self.t.join(timeout=1)
        self.cap.release()


def main():
    # 加载模型（只一次）
    rknn = RKNNLite()
    ret = rknn.load_rknn(MODEL_PATH)
    if ret != 0:
        print(f"加载 RKNN 模型失败: {ret}")
        sys.exit(1)
    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)
    if ret != 0:
        print(f"初始化 NPU 运行时失败: {ret}")
        sys.exit(1)

    # 判断来源: 图片 or 摄像头
    if len(sys.argv) > 1:
        # 图片模式
        img = cv2.imread(sys.argv[1])
        if img is None:
            print(f"无法读取图像: {sys.argv[1]}")
            sys.exit(1)
        input_blob, ratio, offset = letterbox(img, IMG_SIZE)
        input_blob = np.expand_dims(input_blob, axis=0)

        t0 = time.time()
        outputs = rknn.inference(inputs=[input_blob])
        t1 = time.time()

        dets = postprocess(outputs, ratio, offset, CONF_THRES, IOU_THRES)
        draw_detections(img, dets)

        out_path = "result.jpg"
        cv2.imwrite(out_path, img)
        print(f"推理耗时: {(t1 - t0) * 1000:.1f}ms, "
              f"检测到 {len(dets)} 个目标, 保存至 {out_path}")
    else:
        # 摄像头模式 — V4L2 直连 + 后台抓帧
        cap = None
        for cam_id in [0, 1, 2]:
            try:
                cap = V4L2Capture(cam_id)
                print(f"使用 /dev/video{cam_id} (V4L2+MJPEG, 后台抓帧)")
                break
            except RuntimeError:
                pass
        if cap is None:
            print("所有摄像头均不可用")
            sys.exit(1)

        frame = cap.read()
        w, h = frame.shape[1], frame.shape[0]
        DISP_W, DISP_H = 960, 540
        cv2.namedWindow("YOLOv8n RK3588", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLOv8n RK3588", DISP_W, DISP_H)
        print(f"摄像头已启动 {w}x{h}, 按 'q' 退出")

        t_read, t_prep, t_infer, t_post, t_draw, t_show = [], [], [], [], [], []
        print_interval = 30
        frame_count = 0
        while True:
            t0 = time.time()
            frame = cap.read()
            if frame is None:
                break
            t1 = time.time()

            input_blob, ratio, offset = letterbox(frame, IMG_SIZE)
            input_blob = np.expand_dims(input_blob, axis=0)
            t2 = time.time()

            outputs = rknn.inference(inputs=[input_blob])
            t3 = time.time()

            dets = postprocess(outputs, ratio, offset, CONF_THRES, IOU_THRES)
            t4 = time.time()

            draw_detections(frame, dets)
            t5 = time.time()

            for lst, val in [(t_read, t1-t0), (t_prep, t2-t1), (t_infer, t3-t2),
                             (t_post, t4-t3), (t_draw, t5-t4)]:
                lst.append(val)
                if len(lst) > 30:
                    lst.pop(0)

            frame_count += 1
            if frame_count % print_interval == 0:
                avg = lambda v: sum(v) / len(v) * 1000
                print(f"capture:{avg(t_read):.1f}ms prep:{avg(t_prep):.1f}ms "
                      f"NPU:{avg(t_infer):.1f}ms "
                      f"post:{avg(t_post):.1f}ms draw:{avg(t_draw):.1f}ms")

            total = (sum(t_read)/len(t_read) + sum(t_infer)/len(t_infer))
            fps = 1.0 / total if total > 0 else 0
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            disp = cv2.resize(frame, (DISP_W, DISP_H))
            cv2.imshow("YOLOv8n RK3588", disp)
            cv2.waitKey(1)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    rknn.release()


if __name__ == "__main__":
    main()
