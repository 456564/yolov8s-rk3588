import cv2, numpy as np
from rknnlite.api import RKNNLite

rknn = RKNNLite()
rknn.load_rknn('yolov8n.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)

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
pred = outs[0]  # (1, 84, 8400)
scores = pred[:, 4:, :].reshape(-1)  # all class scores (raw, no sigmoid needed)
print(f"scores range: [{scores.min():.4f}, {scores.max():.4f}]")
print(f"scores > 0.2: {(scores > 0.2).sum()}")
print(f"scores > 0.3: {(scores > 0.3).sum()}")
print(f"scores > 0.5: {(scores > 0.5).sum()}")

# sigmoid check
sig = 1/(1+np.exp(-scores))
print(f"after sigmoid > 0.5: {(sig > 0.5).sum()}")
print(f"after sigmoid max: {sig.max():.4f}")

# person class specifically
person_scores = pred[0, 4, :]  # class 0 = person
print(f"person raw min/max: {person_scores.min():.2f} / {person_scores.max():.2f}")
person_sig = 1/(1+np.exp(-person_scores))
print(f"person sig max: {person_sig.max():.4f}")

rknn.release()
