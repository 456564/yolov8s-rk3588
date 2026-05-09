import cv2, numpy as np
from rknnlite.api import RKNNLite
rknn = RKNNLite()
rknn.load_rknn('yolov8n_int8.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)

# 读真实测试图
img = cv2.imread('R-C.jpg')
h, w = img.shape[:2]
r = min(640/h, 640/w)
new_h, new_w = int(h*r), int(w*r)
img = cv2.resize(img, (new_w, new_h))
img = cv2.copyMakeBorder(img, (640-new_h)//2, 640-new_h-(640-new_h)//2,
                         (640-new_w)//2, 640-new_w-(640-new_w)//2,
                         cv2.BORDER_CONSTANT, value=(114,114,114))
blob = np.expand_dims(img, axis=0).astype(np.uint8)
outs = rknn.inference(inputs=[blob])
pred = outs[0]
print(f'shape: {pred.shape}')
for ch in range(0, 84, 10):
    v = pred[0, ch:ch+10, :].reshape(-1)
    nz = (v != 0).sum()
    print(f'  ch{ch:02d}-{ch+9:02d}: [{v.min():.4f}, {v.max():.4f}] nonzero={nz}')
rknn.release()
