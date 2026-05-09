import numpy as np
from rknnlite.api import RKNNLite
rknn = RKNNLite()
rknn.load_rknn('yolov8n_int8.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)
dummy = np.random.randint(0,255,(1,640,640,3),dtype=np.uint8)
outs = rknn.inference(inputs=[dummy])
for i,o in enumerate(outs):
    print(f'out[{i}]: {o.shape}')
rknn.release()
