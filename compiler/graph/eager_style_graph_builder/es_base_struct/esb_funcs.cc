/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "esb_funcs.h"
#include "es_c_graph_builder.h"
#include "es_c_tensor_holder.h"
#include "es_graph_builder.h"
#include "compliant_node_builder.h"
#include "graph/graph.h"
#include "graph/gnode.h"
#include "common/checker.h"

namespace {
const char *kIrTensorAttrName = "value";
const char *kIrTensorAttrType = "VT_TENSOR";
const char *kIrIndexAttrName = "index";
const char *kIrIntAttrType = "VT_INT";
const char *kIrOutputNameY = "y";
const char *kIrInputNameX = "x";
const char *kDefaultGraphName = "graph";

template <typename T, ge::DataType DT>
EsCTensorHolder *EsCreateConst(EsCGraphBuilder *graph, const T *value, const int64_t *dims, int64_t dim_num) {
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(value);
  auto tensor = ge::es::CreateTensor<T, DT>(value, dims, dim_num);
  GE_ASSERT_NOTNULL(tensor);
  auto av = ge::AttrValue();
  GE_ASSERT_GRAPH_SUCCESS(av.SetAttrValue(*tensor));
  auto node = ge::CompliantNodeBuilder(graph->GetGraph())
                  .OpType("Const")
                  .Name(graph->GenerateNodeName("Const").GetString())
                  .IrDefOutputs({{kIrOutputNameY, ge::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                  .IrDefAttrs({{kIrTensorAttrName, ge::CompliantNodeBuilder::kEsAttrOptional, kIrTensorAttrType, av}})
                  .InstanceOutputShape(kIrOutputNameY, tensor->GetTensorDesc().GetShape().GetDims())
                  .InstanceOutputDataType(kIrOutputNameY, DT)
                  .Build();
  return graph->GetTensorHolderFromNode(node, 0);
}
}  // namespace

#ifdef __cplusplus
extern "C" {
#endif
EsCGraphBuilder *EsCreateGraphBuilder(const char *name) {
  if (name == nullptr) {
    name = kDefaultGraphName;
  }
  return new EsCGraphBuilder(name);
}

void EsDestroyGraphBuilder(EsCGraphBuilder *graph) {
  delete graph;
}

EsCTensorHolder *EsCreateGraphInputWithDetails(EsCGraphBuilder *graph, int64_t index, const char *name,
                                               const char *type, C_DataType data_type, C_Format format,
                                               const int64_t *shape, int64_t dim_num) {
  return graph->AddGraphInput(index, name, type, data_type, format, shape, dim_num);
}

EsCTensorHolder *EsCreateGraphInput(EsCGraphBuilder *graph, int64_t index) {
  return graph->AddGraphInput(index, nullptr, nullptr);
}
uint32_t EsSetGraphOutput(EsCTensorHolder *tensor, int64_t output_index) {
  GE_ASSERT_NOTNULL(tensor);
  return static_cast<uint32_t>(tensor->GetOwnerBuilder().SetGraphOutput(tensor, output_index));
}
void *EsBuildGraph(EsCGraphBuilder *graph) {
  return graph->BuildGraph().release();
}
void *EsGetProducer(EsCTensorHolder *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  return &(tensor->GetProducer());
}

EsCGraphBuilder *EsGetOwnerBuilder(EsCTensorHolder *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  return &tensor->GetOwnerBuilder();
}

#define ES_CREATE_CONST(type, cpp_type, ge_type)                                                           \
  EsCTensorHolder *EsCreateConst##type(EsCGraphBuilder *graph, const cpp_type *value, const int64_t *dims, \
                                       int64_t dim_num) {                                                  \
    return EsCreateConst<cpp_type, ge_type>(graph, value, dims, dim_num);                                  \
  }

ES_CREATE_CONST(Int64, int64_t, ge::DT_INT64)
ES_CREATE_CONST(Float, float, ge::DT_FLOAT)
ES_CREATE_CONST(UInt64, uint64_t, ge::DT_UINT64)
ES_CREATE_CONST(Int32, int32_t, ge::DT_INT32)
ES_CREATE_CONST(UInt32, uint32_t, ge::DT_UINT32)

#undef ES_CREATE_CONST
EsCTensorHolder *EsCreateVectorInt64(EsCGraphBuilder *graph, const int64_t *value, int64_t dim) {
  return EsCreateConstInt64(graph, value, &dim, 1);
}
EsCTensorHolder *EsCreateScalarInt64(EsCGraphBuilder *graph, int64_t value) {
  return EsCreateConstInt64(graph, &value, nullptr, 0);
}
EsCTensorHolder *EsCreateScalarInt32(EsCGraphBuilder *graph, int32_t value) {
  return EsCreateConstInt32(graph, &value, nullptr, 0);
}
EsCTensorHolder *EsCreateScalarUInt32(EsCGraphBuilder *graph, uint32_t value) {
  return EsCreateConstUInt32(graph, &value, nullptr, 0);
}
EsCTensorHolder *EsCreateScalarFloat(EsCGraphBuilder *graph, float value) {
  return EsCreateConstFloat(graph, &value, nullptr, 0);
}

EsCTensorHolder *EsCreateVariable(EsCGraphBuilder *graph, int32_t index, const char *name) {
  GE_ASSERT_NOTNULL(graph);
  auto av_index = ge::AttrValue();
  auto index_value = static_cast<int64_t>(index);
  av_index.SetAttrValue(index_value);

  auto node = ge::CompliantNodeBuilder(graph->GetGraph())
                  .OpType("Variable")
                  .Name(name)
                  .IrDefInputs({{kIrInputNameX, ge::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                  .IrDefOutputs({{kIrOutputNameY, ge::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                  .IrDefAttrs({{kIrIndexAttrName, ge::CompliantNodeBuilder::kEsAttrOptional, kIrIntAttrType, av_index}})
                  .Build();

  return graph->GetTensorHolderFromNode(node, 0);
}

uint32_t EsSetShape(EsCTensorHolder *tensor, const int64_t *shape, int64_t dim_num) {
  GE_ASSERT_NOTNULL(tensor);
  if (shape == nullptr) {
    GE_ASSERT_TRUE(dim_num == 0, "When shape is nullptr, dim_num should be 0(means a scalar).");
  }
  return static_cast<uint32_t>(tensor->SetShape(ge::Shape(std::vector<int64_t>(shape, shape + dim_num))));
}
uint32_t EsSetOriginSymbolShape(EsCTensorHolder *tensor, const char *const *shape, int64_t dim_num) {
  GE_ASSERT_NOTNULL(tensor);
  if (shape == nullptr) {
    GE_ASSERT_TRUE(dim_num == 0, "When shape is nullptr, dim_num should be 0(means a scalar).");
  }
  return static_cast<uint32_t>(tensor->SetOriginSymbolShape(shape, dim_num));
}
uint32_t EsSetDataType(EsCTensorHolder *tensor, C_DataType data_type) {
  GE_ASSERT_NOTNULL(tensor);
  return static_cast<uint32_t>(tensor->SetDataType(static_cast<ge::DataType>(data_type)));
}
uint32_t EsSetFormat(EsCTensorHolder *tensor, C_Format format) {
  GE_ASSERT_NOTNULL(tensor);
  return static_cast<uint32_t>(tensor->SetFormat(static_cast<ge::Format>(format)));
}
#define ES_SET_ATTR_FOR_GRAPH(type, value_type, value_expr)                                             \
  uint32_t EsSet##type##AttrForGraph(EsCGraphBuilder *graph, const char *attr_name, value_type value) { \
    GE_ASSERT_NOTNULL(graph);                                                                           \
    auto ge_graph = graph->GetGraph();                                                                  \
    GE_ASSERT_NOTNULL(ge_graph, "You can not set attr for graph after build graph");                    \
    GE_ASSERT_TRUE(ge_graph->IsValid(), "You can not set attr for empty graph, add some node firstly"); \
    ge::AttrValue av;                                                                                   \
    GE_ASSERT_GRAPH_SUCCESS(av.SetAttrValue(value_expr));                                               \
    return static_cast<uint32_t>(ge_graph->SetAttr(attr_name, av));                                     \
  }

#define ES_SET_ATTR_FOR_TENSOR(type, value_type, value_expr)                                              \
  uint32_t EsSet##type##AttrForTensor(EsCTensorHolder *tensor, const char *attr_name, value_type value) { \
    GE_ASSERT_NOTNULL(tensor);                                                                            \
    auto node = tensor->GetProducer();                                                                    \
    ge::AttrValue av;                                                                                     \
    GE_ASSERT_GRAPH_SUCCESS(av.SetAttrValue(value_expr));                                                 \
    return static_cast<uint32_t>(node.SetOutputAttr(attr_name, tensor->GetOutIndex(), av));               \
  }

#define ES_SET_ATTR_FOR_NODE(type, value_type, value_expr)                                              \
  uint32_t EsSet##type##AttrForNode(EsCTensorHolder *tensor, const char *attr_name, value_type value) { \
    GE_ASSERT_NOTNULL(tensor);                                                                          \
    auto node = tensor->GetProducer();                                                                  \
    auto inner_value = value_expr;                                                                      \
    return static_cast<uint32_t>(node.SetAttr(attr_name, inner_value));                                 \
  }

// 生成所有属性设置函数
ES_SET_ATTR_FOR_GRAPH(Int64, int64_t, static_cast<int64_t>(value))
ES_SET_ATTR_FOR_GRAPH(String, const char *, ge::AscendString(value))
ES_SET_ATTR_FOR_GRAPH(Bool, bool, value)

ES_SET_ATTR_FOR_TENSOR(Int64, int64_t, static_cast<int64_t>(value))
ES_SET_ATTR_FOR_TENSOR(String, const char *, ge::AscendString(value))
ES_SET_ATTR_FOR_TENSOR(Bool, bool, value)

ES_SET_ATTR_FOR_NODE(Int64, int64_t, static_cast<int64_t>(value))
ES_SET_ATTR_FOR_NODE(String, const char *, ge::AscendString(value))
ES_SET_ATTR_FOR_NODE(Bool, bool, value)

#undef ES_SET_ATTR_FOR_GRAPH
#undef ES_SET_ATTR_FOR_TENSOR
#undef ES_SET_ATTR_FOR_NODE
#ifdef __cplusplus
}
#endif
