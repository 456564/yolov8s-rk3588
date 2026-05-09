# _*_ coding: utf-8 _*_
# YOLOv8 RKNN 推理 — 适配 9路输出格式 (3尺 x 3)
# 用法: python3 yolov8_detect_np2.py [图片路径]

import cv2, numpy as np, sys, time, threading
from rknnlite.api import RKNNLite

MODEL_PATH = "yolov8s_int8.rknn"
IMG_SIZE = 640
CONF_THRES = 0.5
IOU_THRES = 0.45

CLASSES = ["person"]
TARGET_CLASSES = [0]

# 检测头每层的 stride 和特征图大小
STRIDES = [8, 16, 32]
FM_SIZES = [80, 40, 20]


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * r), int(w * r)
    dh, dw = (new_shape - new_h) // 2, (new_shape - new_w) // 2
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, dh, new_shape - new_h - dh,
                             dw, new_shape - new_w - dw,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def dfl(x):
    """Distribution Focal Loss 解码 (numpy 实现)"""
    n, c, h, w = x.shape
    p_num = 4
    mc = c // p_num
    y = x.reshape(n, p_num, mc, h, w)
    y = np.exp(y - y.max(axis=2, keepdims=True))  # softmax
    y_sum = y.sum(axis=2, keepdims=True)
    y = y / y_sum
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return (y * acc).sum(axis=2)


def postprocess_9head(outputs, r, offset, conf_thres, iou_thres):
    """9路输出后处理: 3头 x (box, cls, mask)"""
    boxes_all, scores_all = [], []
    dw, dh = offset

    for i in range(3):
        # 输出索引: [2*i] = box(64ch), [2*i+1] = cls(80ch), [2*i+2] = mask(1ch)
        grid_h, grid_w = FM_SIZES[i], FM_SIZES[i]
        stride = STRIDES[i]

        box_raw = outputs[3 * i]       # (1, 64, H, W)
        cls_raw = outputs[3 * i + 1]   # (1, 80, H, W) - 已含 sigmoid
        mask_raw = outputs[3 * i + 2]  # (1, 1, H, W)

        # 只看目标类
        cls = cls_raw[:, TARGET_CLASSES, :, :]  # (1, N, H, W)

        # mask x class = 置信度
        score = mask_raw * cls  # (1, N, H, W)
        max_score = score.max(axis=1)  # (1, H, W)
        keep = max_score[0] > conf_thres
        if keep.sum() == 0:
            continue

        # DFL 解码 bbox
        box_decoded = dfl(box_raw)  # (1, 4, H, W)

        # 网格坐标
        gy, gx = np.meshgrid(np.arange(grid_h), np.arange(grid_w),
                             indexing='ij')
        gy, gx = gy.reshape(1, 1, grid_h, grid_w), gx.reshape(1, 1, grid_h, grid_w)

        # xyxy 变换
        box = box_decoded[0]  # (4, H, W)
        x1 = ((gx[0, 0] - box[0]) * stride - dw) / r
        y1 = ((gy[0, 0] - box[1]) * stride - dh) / r
        x2 = ((gx[0, 0] + box[2]) * stride - dw) / r
        y2 = ((gy[0, 0] + box[3]) * stride - dh) / r

        # 遍历非零单元格
        score_np = score[0]  # (N, H, W)
        keep_yy, keep_xx = np.where(keep)
        for k in range(len(keep_yy)):
            cy, cx = keep_yy[k], keep_xx[k]
            best_cls = score_np[:, cy, cx].argmax()
            s = score_np[best_cls, cy, cx]
            if s < conf_thres:
                continue
            boxes_all.append([x1[cy, cx], y1[cy, cx],
                              x2[cy, cx], y2[cy, cx]])
            scores_all.append(s)

    if len(scores_all) == 0:
        return []

    # NMS
    result = np.column_stack([
        np.array(boxes_all),
        np.array(scores_all),
    ])
    keep_nms = cv2.dnn.NMSBoxes(
        result[:, :4].tolist(),
        result[:, 4].tolist(),
        conf_thres, iou_thres,
    )
    if len(keep_nms) > 0:
        out = result[keep_nms.flatten()]
        cls_id = 0  # person
        return np.column_stack([out[:, :4], out[:, 4], np.full(len(out), cls_id)])
    return []


def draw_detections(img, dets):
    for det in dets:
        x1, y1, x2, y2, score, cls_id = det
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"p:{score:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


class V4L2Capture:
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
    rknn = RKNNLite()
    rknn.load_rknn(MODEL_PATH)
    rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)

    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        if img is None:
            print(f"无法读取: {sys.argv[1]}"); sys.exit(1)
        blob, ratio, offset = letterbox(img, IMG_SIZE)
        blob = np.expand_dims(blob, axis=0)

        t0 = time.time()
        outputs = rknn.inference(inputs=[blob])
        t1 = time.time()

        dets = postprocess_9head(outputs, ratio, offset, CONF_THRES, IOU_THRES)
        draw_detections(img, dets)
        cv2.imwrite("result.jpg", img)
        print(f"推理: {(t1-t0)*1000:.1f}ms, 检出: {len(dets)} 目标")
    else:
        cap = None
        for cam_id in [0, 1, 2]:
            try:
                cap = V4L2Capture(cam_id)
                break
            except RuntimeError:
                pass
        if cap is None:
            print("摄像头不可用"); sys.exit(1)

        frame = cap.read()
        w, h = frame.shape[1], frame.shape[0]
        DISP_W, DISP_H = 960, 540
        cv2.namedWindow("YOLO", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLO", DISP_W, DISP_H)
        print(f"摄像头 {w}x{h} 按q退出")

        t_infer, frame_count = [], 0
        while True:
            t0 = time.time()
            frame = cap.read()
            if frame is None:
                break
            blob, ratio, offset = letterbox(frame, IMG_SIZE)
            blob = np.expand_dims(blob, axis=0)

            t1 = time.time()
            outputs = rknn.inference(inputs=[blob])
            t2 = time.time()

            dets = postprocess_9head(outputs, ratio, offset,
                                     CONF_THRES, IOU_THRES)
            draw_detections(frame, dets)
            t3 = time.time()

            t_infer.append(t2 - t1)
            frame_count += 1

            if frame_count % 30 == 0:
                fps = 1.0 / (sum(t_infer) / len(t_infer))
                print(f"NPU FPS: {fps:.1f}")
                t_infer = []
            cv2.putText(frame, f"FPS: {fps:.1f}" if 'fps' in dir() else "FPS: --",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            d = cv2.resize(frame, (DISP_W, DISP_H))
            cv2.imshow("YOLO", d)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    rknn.release()


if __name__ == "__main__":
    main()
