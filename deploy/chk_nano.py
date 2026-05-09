from rknnlite.api import RKNNLite
import numpy as np
rknn = RKNNLite()
rknn.load_rknn('yolov8n_int8.rknn')
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL)
dummy = np.random.randint(0,255,(1,640,640,3),dtype=np.uint8)
outs = rknn.inference(inputs=[dummy])
print(f'outs={len(outs)}')
for i,o in enumerate(outs):
    print(f'[{i}]: sh={o.shape} max={o.max():.4f}')
rknn.release()
