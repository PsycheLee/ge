/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "external/graph/ir_recoverable_node_builder.h"

#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "graph/detail/attributes_holder.h"
#include "graph/ge_attr_value.h"
#include "graph/ge_tensor.h"
#include "graph/op_desc.h"
#include "graph/operator_factory.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/recover_ir_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "framework/common/debug/ge_log.h"

namespace ge {

class IrRecoverableNodeBuilder::Impl {
 public:
  explicit Impl(Graph &graph) : graph_(graph) {}

  void Type(const char_t *type);
  void Name(const char_t *name);
  void AddInput(const char_t *name);
  void AddInput(const char_t *name, const TensorDesc &desc);
  void AddDynamicInput(const char_t *name, uint32_t num);
  void AddDynamicInput(const char_t *name, uint32_t num, const TensorDesc &desc);
  void AddOutput(const char_t *name);
  void AddOutput(const char_t *name, const TensorDesc &desc);
  void AddDynamicOutput(const char_t *name, uint32_t num);
  void AddDynamicOutput(const char_t *name, uint32_t num, const TensorDesc &desc);
  void Attr(const char_t *name, const AttrValue &value);
  std::unique_ptr<GNode> Build(AscendString &error_message);

 private:
  graphStatus ValidateBuildParam(AscendString &error_message) const;
  OpDescPtr CreateOpDesc(AscendString &error_message) const;
  graphStatus SetAttrs(const OpDescPtr &op_desc, AscendString &error_message) const;
  graphStatus RecoverIrDefinition(const OpDescPtr &op_desc, AscendString &error_message) const;
  ComputeGraphPtr GetComputeGraph(AscendString &error_message) const;
  NodePtr AddNode(const ComputeGraphPtr &compute_graph, const OpDescPtr &op_desc, AscendString &error_message) const;

  Graph &graph_;
  std::string name_;
  std::string type_;
  std::vector<std::pair<std::string, TensorDesc>> inputs_;
  std::vector<std::pair<std::string, TensorDesc>> outputs_;
  std::vector<std::pair<std::string, AttrValue>> attrs_;
  bool built_ = false;
};

IrRecoverableNodeBuilder::IrRecoverableNodeBuilder(Graph &graph) : impl_(new (std::nothrow) Impl(graph)) {}

IrRecoverableNodeBuilder::~IrRecoverableNodeBuilder() = default;

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Type(const char_t *type) {
  if (impl_ != nullptr) {
    impl_->Type(type);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::Type(const char_t *type) {
  if (type != nullptr) {
    type_ = type;
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Name(const char_t *name) {
  if (impl_ != nullptr) {
    impl_->Name(name);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::Name(const char_t *name) {
  if (name != nullptr) {
    name_ = name;
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddInput(const char_t *name) {
  if (impl_ != nullptr) {
    impl_->AddInput(name);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddInput(const char_t *name) {
  if (name != nullptr) {
    inputs_.emplace_back(name, TensorDesc());
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddInput(const char_t *name, const TensorDesc &desc) {
  if (impl_ != nullptr) {
    impl_->AddInput(name, desc);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddInput(const char_t *name, const TensorDesc &desc) {
  if (name != nullptr) {
    inputs_.emplace_back(name, desc);
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicInput(const char_t *name, const uint32_t num) {
  if (impl_ != nullptr) {
    impl_->AddDynamicInput(name, num);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddDynamicInput(const char_t *name, const uint32_t num) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      inputs_.emplace_back(std::string(name) + std::to_string(i), TensorDesc());
    }
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicInput(const char_t *name, const uint32_t num,
                                                                      const TensorDesc &desc) {
  if (impl_ != nullptr) {
    impl_->AddDynamicInput(name, num, desc);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddDynamicInput(const char_t *name, const uint32_t num, const TensorDesc &desc) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      inputs_.emplace_back(std::string(name) + std::to_string(i), desc);
    }
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddOutput(const char_t *name) {
  if (impl_ != nullptr) {
    impl_->AddOutput(name);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddOutput(const char_t *name) {
  if (name != nullptr) {
    outputs_.emplace_back(name, TensorDesc());
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddOutput(const char_t *name, const TensorDesc &desc) {
  if (impl_ != nullptr) {
    impl_->AddOutput(name, desc);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddOutput(const char_t *name, const TensorDesc &desc) {
  if (name != nullptr) {
    outputs_.emplace_back(name, desc);
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicOutput(const char_t *name, const uint32_t num) {
  if (impl_ != nullptr) {
    impl_->AddDynamicOutput(name, num);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddDynamicOutput(const char_t *name, const uint32_t num) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      outputs_.emplace_back(std::string(name) + std::to_string(i), TensorDesc());
    }
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicOutput(const char_t *name, const uint32_t num,
                                                                       const TensorDesc &desc) {
  if (impl_ != nullptr) {
    impl_->AddDynamicOutput(name, num, desc);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::AddDynamicOutput(const char_t *name, const uint32_t num, const TensorDesc &desc) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      outputs_.emplace_back(std::string(name) + std::to_string(i), desc);
    }
  }
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Attr(const char_t *name, const AttrValue &value) {
  if (impl_ != nullptr) {
    impl_->Attr(name, value);
  }
  return *this;
}

void IrRecoverableNodeBuilder::Impl::Attr(const char_t *name, const AttrValue &value) {
  if ((name != nullptr) && (value.impl != nullptr)) {
    attrs_.emplace_back(name, value);
  }
}

std::unique_ptr<GNode> IrRecoverableNodeBuilder::Build(AscendString &error_message) {
  if (impl_ == nullptr) {
    error_message = AscendString("Failed to create IrRecoverableNodeBuilder impl");
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return nullptr;
  }
  return impl_->Build(error_message);
}

std::unique_ptr<GNode> IrRecoverableNodeBuilder::Impl::Build(AscendString &error_message) {
  if (ValidateBuildParam(error_message) != GRAPH_SUCCESS) {
    return nullptr;
  }

  const OpDescPtr op_desc = CreateOpDesc(error_message);
  if (op_desc == nullptr) {
    return nullptr;
  }

  if (SetAttrs(op_desc, error_message) != GRAPH_SUCCESS) {
    return nullptr;
  }

  if (RecoverIrDefinition(op_desc, error_message) != GRAPH_SUCCESS) {
    return nullptr;
  }

  const ComputeGraphPtr compute_graph = GetComputeGraph(error_message);
  if (compute_graph == nullptr) {
    return nullptr;
  }

  const NodePtr node_ptr = AddNode(compute_graph, op_desc, error_message);
  if (node_ptr == nullptr) {
    return nullptr;
  }

  std::unique_ptr<GNode> node;
  try {
    node = std::make_unique<GNode>(NodeAdapter::Node2GNode(node_ptr));
  } catch (const std::exception &e) {
    error_message = AscendString(("Failed to create GNode: " + std::string(e.what())).c_str());
    (void)compute_graph->RemoveNode(node_ptr);
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return nullptr;
  }

  built_ = true;
  error_message = AscendString();
  return node;
}

graphStatus IrRecoverableNodeBuilder::Impl::ValidateBuildParam(AscendString &error_message) const {
  if (built_) {
    error_message = AscendString("Build() has already been called on this builder");
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return GRAPH_FAILED;
  }

  if (type_.empty()) {
    error_message = AscendString("Type must be set before Build()");
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return GRAPH_FAILED;
  }

  if (!OperatorFactory::IsExistOp(type_.c_str())) {
    error_message = AscendString(("Op type \"" + type_ + "\" is not registered in OperatorFactory").c_str());
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

OpDescPtr IrRecoverableNodeBuilder::Impl::CreateOpDesc(AscendString &error_message) const {
  OpDescBuilder builder(name_, type_);
  for (const auto &input : inputs_) {
    const auto ge_desc = TensorAdapter::TensorDesc2GeTensorDesc(input.second);
    builder.AddInput(input.first, ge_desc);
  }
  for (const auto &output : outputs_) {
    const auto ge_desc = TensorAdapter::TensorDesc2GeTensorDesc(output.second);
    builder.AddOutput(output.first, ge_desc);
  }
  const OpDescPtr op_desc = builder.Build();
  if (op_desc == nullptr) {
    error_message = AscendString(("Failed to build OpDesc for " + type_).c_str());
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
  }
  return op_desc;
}

graphStatus IrRecoverableNodeBuilder::Impl::SetAttrs(const OpDescPtr &op_desc, AscendString &error_message) const {
  for (const auto &attr : attrs_) {
    const graphStatus ret = op_desc->AttrHolder::SetAttr(attr.first, attr.second.impl->MutableAnyValue());
    if (ret != GRAPH_SUCCESS) {
      error_message = AscendString(("Failed to set attr: " + attr.first).c_str());
      GELOGE(ret, "%s", error_message.GetString());
      return ret;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus IrRecoverableNodeBuilder::Impl::RecoverIrDefinition(const OpDescPtr &op_desc,
                                                                AscendString &error_message) const {
  const graphStatus ret = RecoverIrUtils::RecoverOpDescIrDefinition(op_desc);
  if (ret != GRAPH_SUCCESS) {
    error_message = AscendString(("Failed to recover IR definition for op: " + type_).c_str());
    GELOGE(ret, "%s", error_message.GetString());
    return ret;
  }
  return GRAPH_SUCCESS;
}

ComputeGraphPtr IrRecoverableNodeBuilder::Impl::GetComputeGraph(AscendString &error_message) const {
  graphStatus ret = graph_.SetValid();
  if (ret != GRAPH_SUCCESS) {
    error_message = AscendString("Failed to set graph valid");
    GELOGE(ret, "%s", error_message.GetString());
    return nullptr;
  }
  const ComputeGraphPtr compute_graph = GraphUtilsEx::GetComputeGraph(graph_);
  if (compute_graph == nullptr) {
    error_message = AscendString("Graph is invalid, compute_graph is nullptr");
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
  }
  return compute_graph;
}

NodePtr IrRecoverableNodeBuilder::Impl::AddNode(const ComputeGraphPtr &compute_graph, const OpDescPtr &op_desc,
                                                AscendString &error_message) const {
  const NodePtr node_ptr = compute_graph->AddNode(op_desc);
  if (node_ptr == nullptr) {
    error_message = AscendString(("Failed to add node to graph: " + name_).c_str());
    GELOGE(GRAPH_FAILED, "%s", error_message.GetString());
    return nullptr;
  }
  return node_ptr;
}

}  // namespace ge
