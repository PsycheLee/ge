/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ESC_TENSOR_HOLDER_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ESC_TENSOR_HOLDER_H_
#include "graph/gnode.h"
#include "common/checker.h"
/****************************************************/
// 这部分头文件是符号化能力引入的对内头文件，符号化能力暂时无法对外
#include "graph/symbolizer/symbolic.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "graph/utils/node_adapter.h"
/****************************************************/
struct EsCGraphBuilder;
struct EsCTensorHolder {
 public:
  // 注意，这是个内部类，调用着需要保证传入的`producer`不为空,`index`合法
  EsCTensorHolder(EsCGraphBuilder &owner, const ge::GNode &producer, int32_t index)
      : owner_graph_builder_(owner), producer_(producer), producer_out_index_(index) {}

  ge::Status SetDataType(const ge::DataType data_type) {
    auto td = GetTd();
    td.SetDataType(data_type);
    UpdateTd(td);
    return ge::SUCCESS;
  }

  ge::Status SetFormat(const ge::Format format) {
    GE_ASSERT_SUCCESS(SetOriginFormat(format));
    GE_ASSERT_SUCCESS(SetStorageFormat(format));
    return ge::SUCCESS;
  }

  ge::Status SetOriginFormat(const ge::Format format) {
    auto td = GetTd();
    td.SetOriginFormat(format);
    UpdateTd(td);
    return ge::SUCCESS;
  }

  ge::Status SetStorageFormat(const ge::Format format) {
    auto td = GetTd();
    td.SetFormat(format);
    UpdateTd(td);
    return ge::SUCCESS;
  }
  ge::Status SetOriginShape(const ge::Shape &shape) {
    auto td = GetTd();
    td.SetOriginShape(shape);
    UpdateTd(td);
    return ge::SUCCESS;
  }

  ge::Status SetStorageShape(const ge::Shape &shape) {
    auto td = GetTd();
    td.SetShape(shape);
    UpdateTd(td);
    return ge::SUCCESS;
  }

  ge::Status SetShape(const ge::Shape &shape) {
    GE_ASSERT_SUCCESS(SetOriginShape(shape));
    GE_ASSERT_SUCCESS(SetStorageShape(shape));
    return ge::SUCCESS;
  }

  // 符号化相关能力因为没有对外接口，暂时使用内部接口；后续提供对外接口后，这部分整改掉
  ge::Status SetOriginSymbolShape(const char *const *shape_str, const int64_t shape_str_num) {
    GELOGW("This interface has no compatibility guarantees for now; use with caution!");
    std::vector<ge::Expression> shape;
    shape.reserve(shape_str_num);
    for (int64_t i = 0; i < shape_str_num; ++i) {
      shape.emplace_back(ge::Expression::Parse(shape_str[i]));
    }
    const auto td = GetInnerTd();
    GE_ASSERT_NOTNULL(td);
    const auto attr = td->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(attr);
    attr->symbolic_tensor.MutableOriginSymbolShape().MutableDims() = shape;
    return ge::SUCCESS;
  }

  [[nodiscard]] ge::GNode &GetProducer() {
    return producer_;
  }

  [[nodiscard]] int32_t GetOutIndex() const {
    return producer_out_index_;
  };
  [[nodiscard]] EsCGraphBuilder &GetOwnerBuilder() {
    return owner_graph_builder_;
  }

 private:
  ge::TensorDesc GetTd() {
    ge::TensorDesc td;
    (void)producer_.GetOutputDesc(producer_out_index_, td);
    return td;
  }

  void UpdateTd(const ge::TensorDesc &td) {
    (void)producer_.UpdateOutputDesc(producer_out_index_, td);
  }

  // 待废弃，不要使用此接口
  ge::GeTensorDescPtr GetInnerTd() {
    auto ge_node = ge::NodeAdapter::GNode2Node(producer_);
    GE_ASSERT_NOTNULL(ge_node);
    auto op_desc = ge_node->GetOpDesc();
    return op_desc->MutableOutputDesc(producer_out_index_);
  }
  EsCGraphBuilder &owner_graph_builder_;
  ge::GNode producer_;
  int32_t producer_out_index_;
};

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ESC_TENSOR_HOLDER_H_
