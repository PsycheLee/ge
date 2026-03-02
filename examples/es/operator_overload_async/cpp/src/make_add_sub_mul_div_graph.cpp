/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "es_showcase.h"
#include "utils.h"
#include <memory>
#include "acl/acl.h"
#include "ge/ge_api.h"
using namespace ge;
using namespace ge::es;
namespace {
constexpr int32_t kRunDeviceId = 0;

bool EnsureRunDeviceReady() {
  int32_t current_device = -1;
  const aclError get_device_ret = aclrtGetDevice(&current_device);
  if (get_device_ret == ACL_SUCCESS && current_device == kRunDeviceId) {
    return true;
  }
  return aclrtSetDevice(kRunDeviceId) == ACL_SUCCESS;
}

bool EnsureRunContextReady() {
  if (es_showcase::GetRunAclContext() != nullptr) {
    return aclrtSetCurrentContext(static_cast<aclrtContext>(es_showcase::GetRunAclContext())) == ACL_SUCCESS;
  }
  return EnsureRunDeviceReady();
}

es::EsTensorHolder MakeAddSubMulDivGraph(es::EsTensorHolder input1, es::EsTensorHolder input2) {
  /*
Add原型注释：
REG_OP(Add)
.INPUT(x1, TensorType({DT_BOOL, DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
                       DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
                       DT_COMPLEX64, DT_STRING, DT_COMPLEX32}))
.INPUT(x2, TensorType({DT_BOOL, DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
                       DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
                       DT_COMPLEX64, DT_STRING, DT_COMPLEX32}))
.OUTPUT(y, TensorType({DT_BOOL, DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
                       DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
                       DT_COMPLEX64, DT_STRING, DT_COMPLEX32}))
.OP_END_FACTORY_REG(Add)
*/
  // 操作符重载
  auto add_result = input1 + input2;
  /*
Sub原型注释：
REG_OP(Sub)
  .INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_DOUBLE, DT_UINT8, DT_INT8,
                         DT_UINT16, DT_INT16, DT_INT32, DT_INT64, DT_BOOL,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .INPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_DOUBLE, DT_UINT8, DT_INT8,
                         DT_UINT16, DT_INT16, DT_INT32, DT_INT64, DT_BOOL,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_DOUBLE, DT_UINT8, DT_INT8,
                         DT_UINT16, DT_INT16, DT_INT32, DT_INT64, DT_BOOL,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .OP_END_FACTORY_REG(Sub)

*/
  // 操作符重载
  auto sub_result = input1 - input2;
  /*
Mul原型注释：
REG_OP(Mul)
  .INPUT(x1, "T1")
  .INPUT(x2, "T2")
  .OUTPUT(y, "T3")
  .DATATYPE(T1, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_UINT8, DT_INT8,
                            DT_UINT16, DT_INT16, DT_INT32, DT_INT64, DT_BF16,
                            DT_COMPLEX64, DT_COMPLEX128, DT_COMPLEX32}))
  .DATATYPE(T2, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_UINT8, DT_INT8,
                            DT_UINT16, DT_INT16, DT_INT32, DT_INT64, DT_BF16,
                            DT_COMPLEX64, DT_COMPLEX128, DT_COMPLEX32}))
  .DATATYPE(T3, Promote({"T1", "T2"}))
  .OP_END_FACTORY_REG(Mul)
*/
  // 操作符重载
  auto mul_result = input1 * input2;
  /*
Div原型注释：
REG_OP(Div)
  .INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT8, DT_UINT8, DT_INT32,
                         DT_DOUBLE, DT_INT64, DT_UINT16, DT_INT16,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .INPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT8, DT_UINT8, DT_INT32,
                         DT_DOUBLE, DT_INT64, DT_UINT16, DT_INT16,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT8, DT_UINT8, DT_INT32,
                         DT_DOUBLE, DT_INT64, DT_UINT16, DT_INT16,
                         DT_COMPLEX64, DT_COMPLEX128, DT_BF16, DT_COMPLEX32}))
  .OP_END_FACTORY_REG(Div)
*/
  auto div_result = input1 / input2;
  auto add_sub_mul_div = add_result + sub_result + mul_result + div_result;
  return add_sub_mul_div;
}

int RunGraphWithSession(ge::Session &session, ge::Graph &graph, const std::vector<ge::Tensor> &inputs,
                        std::vector<ge::Tensor> &outputs, const std::string &output_prefix) {
  ge::Utils::PrintTensorsToFile(inputs, "input");
  static uint32_t next = 0;
  const uint32_t graph_id = next++;
  auto ret = session.AddGraph(graph_id, graph);
  if (ret != ge::SUCCESS) {
    std::cout << "AddGraph failed" << std::endl;
    return -1;
  }
  if (!EnsureRunContextReady()) {
    std::cout << "EnsureRunContextReady failed before CompileGraph" << std::endl;
    (void)session.RemoveGraph(graph_id);
    return -1;
  }

  ret = session.CompileGraph(graph_id);
  if (ret != ge::SUCCESS) {
    std::cout << "CompileGraph failed, ret=" << ret << std::endl;
    (void)session.RemoveGraph(graph_id);
    return -1;
  }
  if (!EnsureRunContextReady()) {
    std::cout << "EnsureRunContextReady failed before CreateStream" << std::endl;
    (void)session.RemoveGraph(graph_id);
    return -1;
  }

  aclrtStream stream = nullptr;
  const aclError create_stream_ret = aclrtCreateStream(&stream);
  if (create_stream_ret != ACL_SUCCESS) {
    std::cout << "aclrtCreateStream failed, error code: " << create_stream_ret << std::endl;
    (void)session.RemoveGraph(graph_id);
    return -1;
  }
  if (!EnsureRunContextReady()) {
    std::cout << "EnsureRunContextReady failed before RunGraphWithStreamAsync" << std::endl;
    (void)aclrtDestroyStream(stream);
    (void)session.RemoveGraph(graph_id);
    return -1;
  }

  ret = session.RunGraphWithStreamAsync(graph_id, static_cast<void *>(stream), inputs, outputs);
  if (ret != ge::SUCCESS) {
    std::cout << "RunGraphWithStreamAsync failed" << std::endl;
    (void)aclrtDestroyStream(stream);
    (void)session.RemoveGraph(graph_id);
    return -1;
  }
  if (!EnsureRunContextReady()) {
    std::cout << "EnsureRunContextReady failed before aclrtSynchronizeStream" << std::endl;
    (void)aclrtDestroyStream(stream);
    (void)session.RemoveGraph(graph_id);
    return -1;
  }
  const aclError sync_ret = aclrtSynchronizeStream(stream);
  if (sync_ret != ACL_SUCCESS) {
    std::cout << "aclrtSynchronizeStream failed, error code: " << sync_ret << std::endl;
    (void)aclrtDestroyStream(stream);
    (void)session.RemoveGraph(graph_id);
    return -1;
  }
  (void)EnsureRunContextReady();
  (void)aclrtDestroyStream(stream);
  (void)session.RemoveGraph(graph_id);

  if (es_showcase::GetRunIOMemcpyMode() == es_showcase::IOMemcpyMode::kCopy) {
    std::vector<ge::Tensor> host_outputs;
    if (!ge::Utils::CopyDeviceOutputsToHost(outputs, host_outputs)) {
      std::cout << "CopyDeviceOutputsToHost failed" << std::endl;
      return -1;
    }
    ge::Utils::PrintTensorsToFile(host_outputs, output_prefix);
  } else {
    ge::Utils::PrintTensorsToFile(outputs, output_prefix);
  }
  return 0;
}
}
namespace es_showcase {
int RunGraph(ge::Graph &graph, const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs,
             const std::string &output_prefix) {
  std::map<ge::AscendString, ge::AscendString> options;
  ge::Session session(options);
  return RunGraphWithSession(session, graph, inputs, outputs, output_prefix);
}
std::unique_ptr<ge::Graph> MakeAddSubMulDivGraphByEs() {
  // 1、创建图构建器
  auto graph_builder = std::make_unique<EsGraphBuilder>("MakeAddSubMulDivGraph");
  // 2、创建输入节点
  auto input1 = graph_builder->CreateInput(0, "input1", ge::DT_FLOAT, ge::FORMAT_ND, {2, 2});
  auto input2 = graph_builder->CreateInput(1, "input2", ge::DT_FLOAT, ge::FORMAT_ND, {2, 2});
  auto result = MakeAddSubMulDivGraph(input1, input2);
  // 3、设置输出
  (void) graph_builder->SetOutput(result, 0);
  // 4、构建图
  return graph_builder->BuildAndReset();
}
void MakeAddSubMulDivGraphByEsAndDump() {
  std::unique_ptr<ge::Graph> graph = MakeAddSubMulDivGraphByEs();
  graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("make_add_sub_mul_div_graph"));
}
int MakeAddSubMulDivGraphByEsAndRun() {
  std::unique_ptr<ge::Graph> graph = MakeAddSubMulDivGraphByEs();
  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> outputs;
  if (GetRunIOMemcpyMode() == IOMemcpyMode::kCopy) {
    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    if (!EnsureRunContextReady()) {
      std::cout << "EnsureRunContextReady failed before creating copy-mode tensors" << std::endl;
      return -1;
    }
    ge::Tensor input0;
    ge::Tensor input1;
    ge::Tensor output0;
    if (!ge::Utils::CreateDeviceInputTensor<float>({1.0, 2.0, 3.0, 4.0}, {2, 2}, ge::DT_FLOAT, input0) ||
        !ge::Utils::CreateDeviceInputTensor<float>({1.0, 2.0, 3.0, 4.0}, {2, 2}, ge::DT_FLOAT, input1) ||
        !ge::Utils::CreateDeviceOutputTensor({2, 2}, ge::DT_FLOAT, output0)) {
      std::cout << "Create device tensor for copy mode failed" << std::endl;
      return -1;
    }
    inputs.push_back(input0);
    inputs.push_back(input1);
    outputs.push_back(output0);
    return RunGraphWithSession(session, *graph, inputs, outputs, "AddSubMulDivCopy");
  }

  inputs.push_back(*ge::Utils::StubTensor<float>({1.0, 2.0, 3.0, 4.0}, {2, 2}));
  inputs.push_back(*ge::Utils::StubTensor<float>({1.0, 2.0, 3.0, 4.0}, {2, 2}));
  ge::TensorDesc output_desc(ge::Shape(std::vector<int64_t>{2, 2}), FORMAT_ND, ge::DT_FLOAT);
  output_desc.SetPlacement(ge::kPlacementHost);
  outputs.emplace_back(output_desc);
  return RunGraph(*graph, inputs, outputs, "AddSubMulDivNoCopy");
}
}
