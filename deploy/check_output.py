# _*_ coding: utf-8 _*_
import numpy as np
from rknnlite.api import RKNNLite

rknn = RKNNLite()
rknn.load_rknn('yolov8n.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
dummy = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)
outs = rknn.inference(inputs=[dummy])
o = outs[0]
print(f"shape: {o.shape}")
print(f"min: {o.min():.4f}  max: {o.max():.4f}")
print(f"box > 10: {(o[:,:4,:] > 10).sum()}")
print(f"score > 0.5: {(o[:,4:,:] > 0.5).sum()}")
print(f"score > 0.3: {(o[:,4:,:] > 0.3).sum()}")
rknn.release()
