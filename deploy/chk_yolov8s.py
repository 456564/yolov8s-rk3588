from rknnlite.api import RKNNLite
import cv2, numpy as np
rknn = RKNNLite()
rknn.load_rknn('yolov8s_int8.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)
img = cv2.imread('R-C.jpg')
h,w=img.shape[:2]; r=min(640/h,640/w); nh,nw=int(h*r),int(w*r)
img=cv2.resize(img,(nw,nh))
img=cv2.copyMakeBorder(img,(640-nh)//2,640-nh-(640-nh)//2,(640-nw)//2,640-nw-(640-nw)//2,cv2.BORDER_CONSTANT,value=(114,114,114))
blob=np.expand_dims(img,0)
outs=rknn.inference(inputs=[blob])
print(f'outputs: {len(outs)}')
for i,o in enumerate(outs):
    print(f'  [{i}]: shape={o.shape} max={o.max():.4f}')
rknn.release()
