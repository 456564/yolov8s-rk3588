# _*_ coding: utf-8 _*_
# 板端检查 best_fp16.rknn / best_int8.rknn 输出格式
# 用法: python3 check_best.py [best_fp16.rknn]
#
# 目的: 确认 RKNN 输出 — 单 tensor (1,7,8400) 还是拆成多个
#       确认 bbox 范围 (像素坐标 or 归一化)、score 范围 (logit or sigmoid)

import sys, numpy as np
from rknnlite.api import RKNNLite

MODEL = sys.argv[1] if len(sys.argv) > 1 else "best_fp16.rknn"
print(f"加载: {MODEL}")

rknn = RKNNLite()
rknn.load_rknn(MODEL)
rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)

# 获取 SDK 版本和输出信息
print(f"RKNNLite SDK: {rknn.get_sdk_version()}")

# 构造 dummy 输入
dummy = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)
outs = rknn.inference(inputs=[dummy])

print(f"\n=== 输出 tensor 数量: {len(outs)} ===")
for i, o in enumerate(outs):
    print(f"out[{i}]: shape={o.shape}  dtype={o.dtype}  min={o.min():.4f}  max={o.max():.4f}")

# 分析单 tensor 格式 (如果是)
if len(outs) == 1:
    o = outs[0]
    print(f"\n=== 单 tensor 分析 ===")
    # 确定 shape 布局: (1,7,8400) or (1,8400,7) or (8400,7)
    s = o.shape
    # 找包含 7 和 8400 的维度
    if s == (1, 7, 8400):
        bbox = o[0, :4, :]    # (4, 8400)
        scores = o[0, 4:, :]  # (3, 8400)
        print("格式: (1, 7, 8400) — bbox[0:4,:] + cls[4:7,:]")
    elif s == (1, 8400, 7):
        bbox = o[0, :, :4].T  # (4, 8400)
        scores = o[0, :, 4:].T  # (3, 8400)
        print("格式: (1, 8400, 7) — bbox[:,:4] + cls[:,4:]")
    elif s == (8400, 7):
        bbox = o[:, :4].T      # (4, 8400)
        scores = o[:, 4:].T    # (3, 8400)
        print("格式: (8400, 7) — bbox[:,:4] + cls[:,4:]")
    elif s == (7, 8400):
        bbox = o[:4, :]        # (4, 8400)
        scores = o[4:, :]      # (3, 8400)
        print("格式: (7, 8400) — bbox[0:4,:] + cls[4:7,:]")
    else:
        print(f"未知格式: {s}")
        rknn.release()
        exit(1)

    print(f"  bbox: min={bbox.min():.4f}  max={bbox.max():.4f}  mean={bbox.mean():.4f}")
    print(f"  scores: min={scores.min():.4f}  max={scores.max():.4f}  mean={scores.mean():.4f}")

    # 统计
    sig = 1.0 / (1.0 + np.exp(-scores))
    max_cls = sig.max(axis=0)  # (8400,)
    print(f"\n  sigmoid 后 score max: {max_cls.max():.4f}  min: {max_cls.min():.4f}  mean: {max_cls.mean():.4f}")
    print(f"  score>0.5: {(max_cls>0.5).sum()}  score>0.3: {(max_cls>0.3).sum()}  score>0.1: {(max_cls>0.1).sum()}")
    valid = max_cls > 0.25
    print(f"  score>0.25: {valid.sum()} 个有效检测")
    if valid.sum() > 0:
        best_idx = np.argmax(max_cls)
        best_cls = np.argmax(sig[:, best_idx])
        print(f"  TOP-1: idx={best_idx} cls={best_cls} score={max_cls[best_idx]:.4f}")
        print(f"    bbox=[{bbox[0,best_idx]:.2f}, {bbox[1,best_idx]:.2f}, {bbox[2,best_idx]:.2f}, {bbox[3,best_idx]:.2f}]")
        # 前5个
        top5 = np.argsort(-max_cls)[:5]
        print(f"  TOP-5 indices: {top5}")
        for j, idx in enumerate(top5):
            sc = max_cls[idx]
            cl = np.argmax(sig[:, idx])
            print(f"    [{j}] idx={idx} cls={cl} score={sc:.4f}  bbox={bbox[:,idx]}")

elif len(outs) == 9:
    print("9-tensor 输出 (标准 YOLOv8 格式, 不是 best.onnx 预期格式!)")
    for i, o in enumerate(outs):
        print(f"  out[{i}]: shape={o.shape}")
else:
    print(f"{len(outs)} 个 tensor, 需人工分析")

rknn.release()
print("\n检查完成。对比 ONNX runtime 预期: (1,7,8400), bbox 0~640, class 3")
