/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "external/graph/ir_recoverable_node_builder.h"

#include "graph/detail/attributes_holder.h"
#include "graph/ge_attr_value.h"
#include "graph/ge_tensor.h"
#include "graph/op_desc.h"
#include "graph/operator_factory.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/recover_ir_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "common/checker.h"
#include "framework/common/debug/ge_log.h"

namespace ge {

IrRecoverableNodeBuilder::IrRecoverableNodeBuilder(Graph &graph) : graph_(graph) {}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Type(const char_t *type) {
  if (type != nullptr) {
    type_ = type;
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Name(const char_t *name) {
  if (name != nullptr) {
    name_ = name;
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddInput(const char_t *name) {
  if (name != nullptr) {
    inputs_.emplace_back(name, TensorDesc());
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddInput(const char_t *name, const TensorDesc &desc) {
  if (name != nullptr) {
    inputs_.emplace_back(name, desc);
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicInput(const char_t *name, const uint32_t num) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      inputs_.emplace_back(std::string(name) + std::to_string(i), TensorDesc());
    }
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicInput(const char_t *name, const uint32_t num,
                                                                      const TensorDesc &desc) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      inputs_.emplace_back(std::string(name) + std::to_string(i), desc);
    }
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddOutput(const char_t *name) {
  if (name != nullptr) {
    outputs_.emplace_back(name, TensorDesc());
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddOutput(const char_t *name, const TensorDesc &desc) {
  if (name != nullptr) {
    outputs_.emplace_back(name, desc);
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicOutput(const char_t *name, const uint32_t num) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      outputs_.emplace_back(std::string(name) + std::to_string(i), TensorDesc());
    }
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::AddDynamicOutput(const char_t *name, const uint32_t num,
                                                                       const TensorDesc &desc) {
  if (name != nullptr) {
    for (uint32_t i = 0U; i < num; ++i) {
      outputs_.emplace_back(std::string(name) + std::to_string(i), desc);
    }
  }
  return *this;
}

IrRecoverableNodeBuilder &IrRecoverableNodeBuilder::Attr(const char_t *name, const AttrValue &value) {
  if ((name != nullptr) && (value.impl != nullptr)) {
    attrs_.emplace_back(name, value);
  }
  return *this;
}

std::unique_ptr<GNode> IrRecoverableNodeBuilder::Build(AscendString &error_message) {
  // 0. 防重复调用
  error_message = AscendString("Build() has already been called on this builder");
  GE_ASSERT_TRUE(!built_, error_message.GetString());

  // 1. 参数校验
  error_message = AscendString("Type must be set before Build()");
  GE_ASSERT_TRUE(!type_.empty(), error_message.GetString());

  // 2. 检查算子类型是否在 OperatorFactory 中注册
  error_message = AscendString(("Op type \"" + type_ + "\" is not registered in OperatorFactory").c_str());
  GE_ASSERT_TRUE(OperatorFactory::IsExistOp(type_.c_str()), error_message.GetString());

  // 3. 复用 OpDescBuilder 创建 OpDesc（有端口描述，无 IR 定义）
  OpDescBuilder builder(name_, type_);
  for (auto &input : inputs_) {
    const auto ge_desc = TensorAdapter::TensorDesc2GeTensorDesc(input.second);
    builder.AddInput(input.first, ge_desc);
  }
  for (auto &output : outputs_) {
    const auto ge_desc = TensorAdapter::TensorDesc2GeTensorDesc(output.second);
    builder.AddOutput(output.first, ge_desc);
  }
  const OpDescPtr op_desc = builder.Build();
  error_message = AscendString(("Failed to build OpDesc for " + type_).c_str());
  GE_ASSERT_NOTNULL(op_desc, error_message.GetString());

  // 4. 设置属性
  for (auto &attr : attrs_) {
    error_message = AscendString(("Failed to set attr: " + attr.first).c_str());
    GE_ASSERT_GRAPH_SUCCESS(op_desc->AttrHolder::SetAttr(attr.first, attr.second.impl->MutableAnyValue()),
                            error_message.GetString());
  }

  // 5. 获取 ComputeGraph，确保 Graph 已初始化
  error_message = AscendString("Failed to set graph valid");
  GE_ASSERT_GRAPH_SUCCESS(graph_.SetValid(), error_message.GetString());
  const ComputeGraphPtr compute_graph = GraphUtilsEx::GetComputeGraph(graph_);
  error_message = AscendString("Graph is invalid, compute_graph is nullptr");
  GE_ASSERT_NOTNULL(compute_graph, error_message.GetString());

  // 6. 添加节点到 ComputeGraph
  const NodePtr node_ptr = compute_graph->AddNode(op_desc);
  error_message = AscendString(("Failed to add node to graph: " + name_).c_str());
  GE_ASSERT_NOTNULL(node_ptr, error_message.GetString());

  // 7. IR 恢复
  const graphStatus ret = RecoverIrUtils::RecoverOpDescIrDefinition(op_desc);
  if (ret != GRAPH_SUCCESS) {
    (void)compute_graph->RemoveNode(node_ptr);
  }
  error_message = AscendString(("Failed to recover IR definition for op: " + type_).c_str());
  GE_ASSERT_GRAPH_SUCCESS(ret, error_message.GetString());

  // 8. 标记已构建，包装为 GNode 返回
  built_ = true;
  return std::make_unique<GNode>(NodeAdapter::Node2GNode(node_ptr));
}

}  // namespace ge
