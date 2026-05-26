import cv2, numpy as np, time, threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from rknnlite.api import RKNNLite

MODEL_W, MODEL_H = 640, 640
CONF = 0.6
CLASSES = ["class0", "class1", "class2"]
COLORS = [(0,255,0), (255,0,0), (0,0,255)]  # BGR

# 加载NPU
rknn = RKNNLite()
rknn.load_rknn("deploy/best_fp16.rknn")
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
print("NPU loaded")

# JPEG缓存
latest_jpg = b''
lock = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
        self.end_headers()
        while True:
            with lock:
                jpg = latest_jpg
            if jpg:
                self.wfile.write(b'--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpg))
                self.wfile.write(jpg)
                self.wfile.write(b'\r\n')
            time.sleep(0.03)

def start_server():
    s = HTTPServer(('0.0.0.0', 8080), Handler)
    print("MJPEG: http://板子IP:8080/")
    s.serve_forever()

threading.Thread(target=start_server, daemon=True).start()

# 摄像头
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

print("开始推理...")
n, t0 = 0, time.time()

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w = frame.shape[:2]

    # letterbox
    ratio = min(MODEL_W/w, MODEL_H/h)
    nw, nh = int(w*ratio), int(h*ratio)
    dw, dh = (MODEL_W-nw)//2, (MODEL_H-nh)//2
    blob = np.full((MODEL_H, MODEL_W, 3), 114, dtype=np.uint8)
    blob[dh:dh+nh, dw:dw+nw] = cv2.resize(frame, (nw, nh))
    blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB)

    # 推理
    o = rknn.inference(inputs=[np.expand_dims(blob, 0)])[0]  # (1,7,8400)
    bbox   = o[0, :4, :]   # (4, 8400) cx,cy,w,h
    scores = 1.0/(1.0+np.exp(-o[0, 4:, :]))  # (3, 8400) sigmoid
    max_s = scores.max(axis=0)
    keep = max_s > CONF

    idxs = np.where(keep)[0]
    if len(idxs) > 0:
        best_cls = np.argmax(scores[:, idxs], axis=0)
        best_sc  = max_s[idxs]

        # cxcywh → x1y1x2y2 (640空间 → 原图)
        cx, cy, bw, bh = bbox[:, idxs]
        x1 = (cx - bw/2 - dw) / ratio
        y1 = (cy - bh/2 - dh) / ratio
        x2 = (cx + bw/2 - dw) / ratio
        y2 = (cy + bh/2 - dh) / ratio

        # 简单NMS
        boxes = np.stack([x1, y1, x2, y2, best_sc, best_cls.astype(float)], axis=1)
        boxes = boxes[(-boxes[:, 4]).argsort()]
        keep_idx = []
        for i in range(len(boxes)):
            ok = True
            for j in keep_idx:
                ix1, iy1 = max(boxes[i,0], boxes[j,0]), max(boxes[i,1], boxes[j,1])
                ix2, iy2 = min(boxes[i,2], boxes[j,2]), min(boxes[i,3], boxes[j,3])
                iou = (max(0,ix2-ix1)*max(0,iy2-iy1)) / ((boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1]) + (boxes[j,2]-boxes[j,0])*(boxes[j,3]-boxes[j,1]) - max(0,ix2-ix1)*max(0,iy2-iy1) + 1e-6)
                if iou > 0.3: ok = False; break
            if ok: keep_idx.append(i)

        for i in keep_idx:
            x1, y1, x2, y2, sc, cl = boxes[i]
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            x1, y1 = max(0,x1), max(0,y1)
            x2, y2 = min(w-1,x2), min(h-1,y2)
            if x1 >= x2 or y1 >= y2: continue
            col = COLORS[int(cl) % 3]
            cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
            cv2.putText(frame, f"{CLASSES[int(cl)%3]} {sc:.2f}", (x1, y1-4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            cx_px, cy_px = (x1+x2)//2, (y1+y2)//2
            cv2.circle(frame, (cx_px, cy_px), 3, col, -1)

    if (n+1) % 15 == 0:
        fps = (n+1)/(time.time()-t0)
        print(f"  frame#{n+1}: {len(keep_idx) if len(idxs)>0 else 0} dets  FPS:{fps:.1f}")
    cv2.putText(frame, f"FPS:{n/(time.time()-t0+1e-6):.0f}", (8,20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    _, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with lock:
        latest_jpg = jpg.tobytes()
    n += 1

cap.release()
rknn.release()
