import onnx

m = onnx.load('yolov8n.onnx')
sig_nodes = [n for n in m.graph.node if n.op_type == 'Sigmoid']
print(f'移除 {len(sig_nodes)} 个 Sigmoid 节点')

for n in sig_nodes:
    inp = n.input[0]
    out = n.output[0]
    for cons in m.graph.node:
        for i, ci in enumerate(cons.input):
            if ci == out:
                cons.input[i] = inp
    m.graph.node.remove(n)

onnx.save(m, 'yolov8n_nosig.onnx')
print('保存: yolov8n_nosig.onnx')
