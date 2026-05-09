import cv2, numpy as np
from rknnlite.api import RKNNLite
rknn = RKNNLite()
rknn.load_rknn('yolov8n_int8.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)
img = cv2.imread('R-C.jpg')
h,w=img.shape[:2]
r=min(640/h,640/w)
nh,nw=int(h*r),int(w*r)
img=cv2.resize(img,(nw,nh))
img=cv2.copyMakeBorder(img,(640-nh)//2,640-nh-(640-nh)//2,(640-nw)//2,640-nw-(640-nw)//2,cv2.BORDER_CONSTANT,value=(114,114,114))
blob=np.expand_dims(img,0)
outs=rknn.inference(inputs=[blob])
pred = outs[0]
# class scores (ch4+)
scores = pred[:, 4:, :].reshape(-1)
print(f'scores: [{scores.min():.4f}, {scores.max():.4f}]')
print(f'>0.2: {(scores>0.2).sum()}  >0.5: {(scores>0.5).sum()}')
# sigmoid test
sig = 1/(1+np.exp(-scores))
print(f'sigmoid >0.5: {(sig>0.5).sum()}, max={sig.max():.4f}')
# person class
ps = pred[0, 4, :]
print(f'person raw: [{ps.min():.2f}, {ps.max():.2f}]')
print(f'person sig: max={1/(1+np.exp(-ps)).max():.4f}')
rknn.release()
