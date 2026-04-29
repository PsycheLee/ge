#!/usr/bin/env python3
from onnx import helper, TensorProto
import onnx

batch, m, k, n = 4, 3, 5, 2
x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [batch, m, k])
w = helper.make_tensor_value_info('w', TensorProto.FLOAT, [k, n])
y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [batch, m, n])

matmul_node = helper.make_node('MatMul', inputs=['x', 'w'], outputs=['y'], name='batch_matmul')
graph = helper.make_graph([matmul_node], 'BatchMatMulModel', [x, w], [y])
model = helper.make_model(graph, producer_name='batch_matmul_test')
model.opset_import[0].version = 11

onnx.checker.check_model(model)
onnx.save(model, 'model.onnx')
print(f"[INFO] Model saved: x=[{batch},{m},{k}], w=[{k},{n}], y=[{batch},{m},{n}]")
