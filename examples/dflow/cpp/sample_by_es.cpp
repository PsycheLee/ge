/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <map>
#include <string>
#include "all_ops.h"
#include "es_BatchNorm.h"
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "flow_graph/data_flow.h"
#include "node_builder.h"
#include "ge/es_graph_builder.h"

using namespace ge;
using namespace ge::es;
using namespace dflow;

namespace {
constexpr int32_t kFeedTimeout = 3000;
constexpr int32_t kFetchTimeout = 30000;

es::EsTensorHolder MakeBatchNormGraph(es::EsTensorHolder input, es::EsTensorHolder mean, es::EsTensorHolder variance,
                                      EsGraphBuilder &graph_builder) {
  auto scale = graph_builder.CreateConst(std::vector<float>{1.0f, 1.0f, 1.0f}, std::vector<int64_t>{3});
  auto offset = graph_builder.CreateConst(std::vector<float>{0.0f, 0.0f, 0.0f}, std::vector<int64_t>{3});
  auto batchnorm = BatchNorm(input, scale, offset, mean, variance, 1e-4f, "NCHW", false);
  return batchnorm.y;
}

ge::Graph MakeBatchNormGraphByEs() {
  // 1、创建图构建器
  auto graph_builder = std::make_unique<EsGraphBuilder>("MakeBatchNormGraph");
  // 2、创建输入节点
  auto input = graph_builder->CreateInput(0, "input", ge::DT_FLOAT, ge::FORMAT_NCHW, {1, 3, 1, 2});
  auto mean = graph_builder->CreateInput(1, "mean", ge::DT_FLOAT, ge::FORMAT_ND, {3});
  auto variance = graph_builder->CreateInput(2, "variance", ge::DT_FLOAT, ge::FORMAT_ND, {3});
  auto result = MakeBatchNormGraph(input, mean, variance, *graph_builder);
  // 3、设置输出
  (void)graph_builder->SetOutput(result, 0);
  // 4、构建图
  auto graph = graph_builder->BuildAndReset();
  return *graph;
}

dflow::FlowGraph BuildDataFlow() {
  dflow::FlowGraph flow_graph("flow_graph");
  auto data0 = FlowData("Data0", 0);
  auto data1 = FlowData("Data1", 1);
  auto data2 = FlowData("Data2", 2);

  BuildBasicConfig graph_build_cfg = {"node2", 3, 1, "../config/batch_norm_graph.json"};
  auto node2 = BuildGraphNode(graph_build_cfg, MakeBatchNormGraphByEs).SetInput(0, data0).SetInput(1, data1).
                                                                       SetInput(2, data2);

  std::vector<FlowOperator> inputs_operator{data0, data1, data2};
  std::vector<FlowOperator> outputs_operator{node2};
  flow_graph.SetInputs(inputs_operator).SetOutputs(outputs_operator);
  return flow_graph;
}
} // namespace

int32_t run_by_ge() {
  // Build dataflow graph
  auto graph = MakeBatchNormGraphByEs();

  // Initialize
  std::map<ge::AscendString, AscendString> config = {{"ge.graphRunMode", "0"}};
  auto ge_ret = ge::GEInitialize(config);
  if (ge_ret != ge::SUCCESS) {
    std::cout << "ERROR=====GeInitialize failed.=======" << std::endl;
    return ge_ret;
  }

  // Create Session
  std::map<ge::AscendString, ge::AscendString> options;
  std::shared_ptr<ge::Session> session = std::make_shared<ge::Session>(options);
  if (session == nullptr) {
    std::cout << "ERROR=======Create session failed===========" << std::endl;
    ge::GEFinalize();
    return ge_ret;
  }

  std::map<ge::AscendString, ge::AscendString> graph_options = {{"ge.externalWeight", "1"}};
  // Add graph
  ge_ret = session->AddGraph(0, graph, graph_options);
  if (ge_ret != ge::SUCCESS) {
    std::cout << "ERROR=======Add graph failed===========" << std::endl;
    ge::GEFinalize();
    return ge_ret;
  }

  // Prepare Inputs
  std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> mean_data = {2.0f, 4.0f, 6.0f};
  std::vector<float> variance_data = {0.5f, 0.5f, 0.5f};

  ge::Tensor input_tensor;
  ge::TensorDesc desc(ge::Shape({1, 3, 1, 2}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  input_tensor.SetTensorDesc(desc);
  input_tensor.SetData((uint8_t *)input_data.data(), sizeof(float) * input_data.size());

  ge::Tensor mean_tensor;
  ge::TensorDesc mean_desc(ge::Shape({3}), ge::FORMAT_ND, ge::DT_FLOAT);
  mean_tensor.SetTensorDesc(mead_desc);
  mean_tensor.SetData((uint8_t *)mean_data.data(), sizeof(float) * mean_data.size());

  ge::Tensor variance_tensor;
  ge::TensorDesc variance_desc(ge::Shape({3}), ge::FORMAT_ND, ge::DT_FLOAT);
  variance_tensor.SetTensorDesc(variance_desc);
  variance_tensor.SetData((uint8_t *)variance_data.data(), sizeof(float) * variance_data.size());

  ge::DataFlowInfo data_flow_info;
  std::vector<ge::Tensor> inputs = {input_tensor, mean_tensor, variance_tensor};
  std::vector<ge::Tensor> outputs;
  ge_ret = session->RunGraph(0, inputs, outputs);
  std::cout << "TEST=======run case end, ge_ret=" << ge_ret << "===========" << std::endl;
  ge::GEFinalize();
  return 0;
}

int32_t run_by_dflow() {
  // Build dataflow graph
  auto flow_graph = BuildDataFlow();

  // Initialize
  std::map<ge::AscendString, AscendString> config = {
      {"ge.exec.deviceId", "0"},
      {"ge.experiment.data_flow_deploy_info_path", "../config/data_flow_deploy_info.json"},
      {"ge.graphRunMode", "0"}};
  auto ge_ret = ge::GEInitialize(config);
  if (ge_ret != ge::SUCCESS) {
    std::cout << "ERROR=====GeInitialize failed.=======" << std::endl;
    return ge_ret;
  }

  // Create Session
  std::map<ge::AscendString, ge::AscendString> options;
  std::shared_ptr<ge::Session> session = std::make_shared<ge::Session>(options);
  if (session == nullptr) {
    std::cout << "ERROR=======Create session failed===========" << std::endl;
    ge::GEFinalize();
    return ge_ret;
  }

  std::map<ge::AscendString, ge::AscendString> graph_options = {{"ge.externalWeight", "1"}};
  // Add graph
  ge_ret = session->AddGraph(0, flow_graph.ToGeGraph(), graph_options);
  if (ge_ret != ge::SUCCESS) {
    std::cout << "ERROR=======Add graph failed===========" << std::endl;
    ge::GEFinalize();
    return ge_ret;
  }

  // Prepare Inputs
  std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> mean_data = {2.0f, 4.0f, 6.0f};
  std::vector<float> variance_data = {0.5f, 0.5f, 0.5f};

  ge::Tensor input_tensor;
  ge::TensorDesc desc(ge::Shape({1, 3, 1, 2}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  input_tensor.SetTensorDesc(desc);
  input_tensor.SetData((uint8_t *)input_data.data(), sizeof(float) * input_data.size());

  ge::Tensor mead_tensor;
  ge::TensorDesc mead_desc(ge::Shape({3}), ge::FORMAT_ND, ge::DT_FLOAT);
  mead_tensor.SetTensorDesc(mead_desc);
  mead_tensor.SetData((uint8_t *)mean_data.data(), sizeof(float) * mean_data.size());

  ge::Tensor variance_tensor;
  ge::TensorDesc variance_desc(ge::Shape({3}), ge::FORMAT_ND, ge::DT_FLOAT);
  variance_tensor.SetTensorDesc(variance_desc);
  variance_tensor.SetData((uint8_t *)variance_data.data(), sizeof(float) * variance_data.size());

  ge::DataFlowInfo data_flow_info;
  std::vector<ge::Tensor> inputs_data = {input_tensor, mead_tensor, variance_tensor};

  // FeedInput
  const size_t loop_num = 4;
  for (size_t i = 0; i < loop_num; ++i) {
    ge_ret = session->FeedDataFlowGraph(0, inputs_data, data_flow_info, kFeedTimeout);
    if (ge_ret != ge::SUCCESS) {
      std::cout << "ERROR=======Feed data failed===========" << std::endl;
      ge::GEFinalize();
      return ge_ret;
    }
  }

  // outputs
  for (size_t i = 0; i < loop_num; ++i) {
    std::vector<ge::Tensor> outputs_data;
    ge_ret = session->FetchDataFlowGraph(0, outputs_data, data_flow_info, kFetchTimeout);
    if (ge_ret != ge::SUCCESS) {
      std::cout << "ERROR=======Fetch data failed===========" << std::endl;
      ge::GEFinalize();
      return ge_ret;
    }
  }
  std::cout << "TEST=======run case success===========" << std::endl;
  ge::GEFinalize();
  return 0;
}

int32_t main(int32_t argc, char **argv) {
  if (argc != 2) {
    std::cout << "Usage: " << argv[0] << " <ge/dflow>" << std::endl;
    return 1;
  }
  if (argv[1] == std::string("dflow")) {
    std::cout << "=============run by dflow" << std::endl;
    return run_by_dflow();
  } else if (argv[1] == std::string("ge")) {
    std::cout << "=============run by ge" << std::endl;
    return run_by_ge();
  } else {
    std::cout << "Usage: " << argv[0] << " <ge/dflow>" << std::endl;
    return 2;
  }
}