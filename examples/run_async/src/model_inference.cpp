/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "model_inference.h"
#include <acl.h>
#include <iostream>
#include <utility>
#include <tensorflow_parser.h>

namespace gerec {
ModelInference::Builder::Builder(const std::string& modelPath, const ModelType& modelType, uint64_t deviceId) {
  infer_params_.model_path_ = modelPath;
  infer_params_.model_type_ = modelType;
  infer_params_.device_id_ = deviceId;
}

ModelInference::Builder &ModelInference::Builder::GraphParserParams(
    const std::map<ge::AscendString, ge::AscendString> &parserParams) {
  infer_params_.parser_params_ = parserParams;
  return *this;
}

std::unique_ptr<ModelInference> ModelInference::Builder::Build() {
  return std::make_unique<ModelInference>(infer_params_);
}

ModelInference::ModelInference(const InferenceParams &inference_params)
  : model_path_(inference_params.model_path_),
    model_type_(inference_params.model_type_),
    device_id_(inference_params.device_id_)
    parser_params_(inference_params.parser_params_) {
}

inline void FreeDevice(std::vector<gert::Tensor> &device_tensors) {
  for (auto &t : device_tensors) {
    if (t.GetAddr() != nullptr) aclrtFree(t.GetAddr());
  }
}

inline bool CopySingle(const std::vector<gert::Tensor> &src, std::vector<gert::Tensor> &dst, aclrtMemcpyKind kind) {
  if (src.size() != dst.size()) return false;
  for (size_t i = 0; i < src.size(); ++i) {
    size_t bytes = src[i].GetSize();
    aclError aerr = aclrtMemcpy(dst[i].GetAddr(), bytes,
                                src[i].GetAddr(), bytes,
                                kind);
    if (aerr != ACL_ERROR_NONE) {
      std::cerr << "CopySingle failed at index " << i
          << ", ret=" << aerr << std::endl;
      return false;
    }
  }
  return true;
}

inline bool CopyH2D(const std::vector<gert::Tensor> &host, std::vector<gert::Tensor> &dev) {
  return CopySingle(host, dev, ACL_MEMCPY_HOST_TO_DEVICE);
}

inline bool CopyD2H(const std::vector<gert::Tensor> &dev, std::vector<gert::Tensor> &host) {
  return CopySingle(dev, host, ACL_MEMCPY_DEVICE_TO_HOST);
}

inline bool MakeDeviceTensorFromHost(const std::vector<gert::Tensor> &host_tensors,
                                     std::vector<gert::Tensor> &device_tensors) {
  device_tensors.clear();
  device_tensors.reserve(host_tensors.size());
  for (const auto &ht : host_tensors) {
    const size_t bytes = ht.GetSize();
    void *dev = nullptr;
    aclError aerr = aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (aerr != ACL_ERROR_NONE) {
      std::cerr << "aclrtMalloc failed, ret=" << aerr << std::endl;
      return false;
    }
    gert::TensorData td(dev, nullptr, bytes, gert::kOnDeviceHbm);
    gert::Tensor dt;
    dt.SetData(std::move(td));
    device_tensors.emplace_back(std::move(dt));
  }
  return true;
}

ModelInference::~ModelInference() {
  ge::GEFinalize();
  if (stream_ != nullptr) {
    // 确保所有任务执行完成
    aclrtSynchronizeStream(stream_);
    aclrtDestroyStream(stream_);
    stream_ = nullptr;
  }
  aclrtResetDevice(device_id_);
}

ge::Status ModelInference::Init() {
  std::map<ge::AscendString, ge::AscendString> session_options = {
      {ge::AscendString("ge.exec.precision_mode"), ge::AscendString("allow_fp32_to_fp16")}
  };
  if (!ai_core_num_.empty()) {
    session_options.emplace(ge::AscendString("ge.aicoreNum"), ge::AscendString(ai_core_num_.c_str()));
  }
  std::map<ge::AscendString, ge::AscendString> global_options = {
      {ge::AscendString("ge.graphRunMode"), ge::AscendString("0")}
  };
  // 初始化GE资源
  ge::Status gerr = ge::GEInitialize(global_options);
  if (gerr != ge::SUCCESS) {
    std::cerr << "GEInitialize failed!" << std::endl;
    return ge::FAILED;
  }
  std::cout << "GE Initialize success!" << std::endl;
  // 创建session资源，此资源可以共享
  session_ = std::make_shared<ge::Session>(session_options);
  // 执行时初始化device资源
  aclError aerr = aclrtSetDevice(device_id_);
  if (aerr != ACL_ERROR_NONE) {
    std::cerr << "aclrtSetDevice failed, ret=" << aerr << std::endl;
    return;
  }
  // 创建流
  aerr = aclrtCreateStream(&stream_);
  if (aerr != ACL_ERROR_NONE) {
    std::cerr << "aclrtCreateStream failed, ret=" << aerr << std::endl;
    return;
  }
  std::cout << "ModelInference Init success." << std::endl;
  return ge::SUCCESS;
}

std::unique_ptr<ge::Graph> ModelInference::ParseGraph() {
  auto graph = std::make_unique<ge::Graph>();
  // 加载air模型
  if (model_type_ == ModelType::kAir) {
    if (graph->LoadFromFile(model_path.c_str()) != ge::GRAPH_SUCCESS) {
      std::cerr << "Failed to parse Air graph" << std::endl;
      return nullptr;
    }
    return graph;
  }
  // 解析onnx模型
  if (model_type_ == ModelType::kOnnx) {
    ge::graphStatus pstat = aclgrphParseONNX(model_path_.c_str(), parser_params_, *graph);
    if (pstat != ge::GRAPH_SUCCESS) {
      std::cerr << "Failed to parse onnx graph, status=" << pstat << std::endl;
      return nullptr;
    }
    return graph;
  }
  // 读取tensorflow模型
  if (model_type_ == ModleType::kTensorflow) {
    ge::graphStatus pstat = aclgrphParseTensorFlow(model_path_.c_str(), parser_params_, *graph);
    if (pstat != ge::GRAPH_SUCCESS) {
      std::cerr << "Failed to parse TF graph, status=" << pstat << std::endl;
      return nullptr;
    }
    return graph;
  }
  return nullptr;
}

ge::Status ModelInference::Compile() {
  auto graph = ParseGraph();
  uint32_t graph_id_ = 0;
  auto gerr = session_->AddGraph(graph_id_, *graph);
  if (gerr != ge::SUCCESS) {
    std::cerr << "AddGraph failed for graph " << i << std::endl;
    return ge::FAILED;
  }
  gerr = session_->CompileGraph(graph_id_);
  if (gerr != ge::SUCCESS) {
    std::cerr << "Compile failed for graph " << i << std::endl;
    return ge::FAILED;
  }
  std::cout << "Graph[" << graph_id_ << "] compiled successfully!" << std::endl;
  std::cout << "ModelInference Compile success." << std::endl;
  return ge::SUCCESS;
}

ge::Status ModelInference::ConstructInputOutputDeviceTensor(
    const std::shared_ptr<std::vector<gert::Tensor>> &host_inputs,
    const std::shared_ptr<std::vector<gert::Tensor>> &host_outputs,
    std::vector<gert::Tensor> &device_inputs,
    std::vector<gert::Tensor> &device_outputs) {
  if (!MakeDeviceTensorFromHost(*host_inputs, device_inputs)) {
    return ge::FAILED;
  }
  if (!MakeDeviceTensorFromHost(*host_outputs, device_outputs)) {
    FreeDevice(device_inputs);
    return ge::FAILED;
  }
  if (!CopyH2D(*host_inputs, device_inputs, false)) {
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

ge::Status ModelInference::RunGraph(const std::shared_ptr<std::vector<gert::Tensor>> &host_inputs,
                                    const std::shared_ptr<std::vector<gert::Tensor>> &host_outputs) {
  if (!session_) {
    std::cerr << "Session not initialized!" << std::endl;
    return ge::FAILED;
  }
  // 加载模型
  ge::Status gerr = session->LoadGraph(graph_id_, {}, stream);
  if (gerr != ge::SUCCESS) {
    std::cerr << "LoadGraph failed!" << std::endl;
    return ge::FAILED;
  }
  std::cout << "LoadGraph [" << graph_id_ << "] success!" << std::endl;
  // h2d拷贝
  std::vector<gert::Tensor> device_inputs;
  std::vector<gert::Tensor> device_outputs;
  if (ConstructInputOutputDeviceTensor(host_inputs, host_outputs, device_inputs, device_outputs))
  // 模型异步执行
  ge::Status ret = session->
      ExecuteGraphWithStreamAsync(graph_id_, stream_, device_inputs,
                                  device_outputs);
  if (ret != ge::SUCCESS) {
    std::cerr << "ExecuteGraphWithStreamAsync failed!" << std::endl;
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return ge::FAILED;
  }
  // 流同步
  aclError aerr = aclrtSynchronizeStream(worker->stream);
  if (aerr != ACL_ERROR_NONE) {
    std::cerr << "Synchronize stream failed after executeGraphWithStreamAsync, ret=" << aerr << std::endl;
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return;
  }

  if (!CopyD2H(device_outputs, *host_outputs, false)) {
    FreeDevice(device_inputs);
    FreeDevice(device_outputs);
    return;
  }

  FreeDevice(device_inputs);
  FreeDevice(device_outputs);
  return ge::SUCCESS;
}
} // namespace gerec