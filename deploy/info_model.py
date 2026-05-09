from rknnlite.api import RKNNLite
rknn = RKNNLite()
rknn.load_rknn('yolov8n.rknn')
sdk = rknn.get_sdk_version()
print(f"SDK: {sdk}")
# 可查: query, eval_perf
print([m for m in dir(rknn) if not m.startswith('_')])
