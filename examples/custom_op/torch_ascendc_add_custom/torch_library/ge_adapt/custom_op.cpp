/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * 遵循CANN Open Software License Agreement Version 2.0协议
 */
#include <cmath>
#include <fstream>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"
using namespace ge;

// 声明Kernel函数（与add_custom.asc中的__global__函数匹配）
extern "C" __global__ void add_custom(uint8_t* xGm, uint8_t* yGm, uint8_t* zGm, size_t tensorSize);

class AddCustom : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 获取算子输入 Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);

    // 申请输出内存
    const gert::StorageShape &output_shape = input_x->GetShape();
    size_t tensor_size = input_x->GetSize();
    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type, tensor_size);
    void *z_addr = output_z->GetAddr();

    // 获取当前NPU流（关键：原代码缺失流参数）
    aclrtStream stream = aclrtGetStream();
    uint32_t num_block = 8;

    // 修正内核调用：补充stream参数
    add_custom<<<num_block, stream>>>(
        (uint8_t*)(input_x->GetAddr()),
        (uint8_t*)(input_y->GetAddr()),
        (uint8_t*)(z_addr),
        tensor_size
    );
    return GRAPH_SUCCESS;
  }
};

// 注册GE自定义算子（my_add）
REG_OP(my_add)
    .INPUT(x, TensorType({DT_FLOAT16}))  // 精简类型：仅匹配样例的float16
    .INPUT(y, TensorType({DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(my_add);

// 形状推导函数
ge::graphStatus InferShapeForAdd(InferShapeContext *context) {
  GELOGD("InferShapeForAdd start");
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);

  // 严格校验输入形状（匹配样例8*2048）
  if (input_shape_0.GetDimNum() != 2 || input_shape_1.GetDimNum() != 2) {
    GELOGE(ge::PARAM_INVALID, "Input must be 2D tensor (8*2048)!");
    return ge::GRAPH_FAILED;
  }
  if (input_shape_0.GetDim(0) != 8 || input_shape_0.GetDim(1) != 2048 ||
      input_shape_1.GetDim(0) != 8 || input_shape_1.GetDim(1) != 2048) {
    GELOGE(ge::PARAM_INVALID, "Input shape must be 8*2048!");
    return ge::GRAPH_FAILED;
  }

  // 输出形状与输入一致
  *output_shape = input_shape_0;
  return ge::GRAPH_SUCCESS;
}

// 绑定形状推导和数据类型推导
IMPL_OP(my_add)
  .InferShape(InferShapeForAdd)
  .InferOutDataTypeSameWithFirstInput();
