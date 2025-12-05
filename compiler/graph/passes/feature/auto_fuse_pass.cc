/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/feature/auto_fuse_pass.h"

#include "op_desc_utils.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/symbolic/codegen/guard_codegen.h"
#include "common/checker.h"
#include "ge_common/ge_api_error_codes.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/symbolizer/symbolic.h"
#include "graph/ge_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/attribute_group/attr_group_shape_env.h"
#include "graph/utils/node_utils.h"
#include "autofuse_frame/autofuse_frames.h"
#include "common/ge_types.h"
#include "mmpa/mmpa_api.h"
#include "graph/optimize/symbolic/shape_env_guarder.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "common/plugin/ge_make_unique_util.h"
#include "graph/operator_factory.h"
#include "graph/passes/base_pass.h"

namespace ge {
namespace {
// 标记ascbc node的引擎为AiCoreEngine
Status MarkEngineAttrForAutofuseNode(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetDirectNode()) {
    const auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (OpTypeUtils::IsAutofuseNode(op_desc)) {
      op_desc->SetOpEngineName(kEngineNameAiCore);
      op_desc->SetOpKernelLibName(kEngineNameAiCore);
      // AscBacendOp复用Tbe流程，设置ImplyType为TVM
      AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, static_cast<int32_t>(domi::ImplyType::TVM));
      (void)ge::AttrUtils::SetStr(op_desc, ge::kAttrLowingFunc, "kAutoFuseLoweringFunc");
    }
  }
  return SUCCESS;
}
class AutofuseCounter : public Counter {
 public:
  AutofuseCounter() = default;
  ~AutofuseCounter() override = default;
  int64_t NextId() override {
    return unique_id_.fetch_add(1);
  }
 private:
  std::atomic<int64_t> unique_id_{0L};
};

class DecomposeLargeConstPass {
 public:
  static Status Run(const ComputeGraphPtr &graph);

 private:
  static Status TryDecompose(const NodePtr &node, bool &decomposed);

  template <typename T>
  static bool CheckIsBrc(const T *buffer, int64_t block_num, int64_t block_size, int64_t dim_size,
                         int64_t element_num) {
    for (int64_t k = 0; k < block_num; ++k) {
      auto buffer_base = buffer + k * block_size;
      std::vector<T> lhs(buffer_base, buffer_base + element_num);
      for (int64_t j = 1; j < dim_size; ++j) {
        std::vector<T> rhs(buffer_base + j * element_num, buffer_base + j * element_num + element_num);
        if (lhs != rhs) {
          return false;
        }
      }
    }
    return true;
  }

  template <typename T>
  static void ResolveTileMultiples(const T *buffer, const GeShape &shape, std::vector<int64_t> &multiples) {
    const auto &dims = shape.GetDims();
    int64_t elt_num = 1;
    int64_t block_num = shape.GetShapeSize();
    int64_t block_size = 1;
    for (auto i = static_cast<int32_t>(dims.size()); i > 0; --i) {
      auto dim_size = dims[i - 1];
      if (dim_size == 1) {
        multiples.insert(multiples.begin(), 1);
        continue;
      }
      block_size = block_size * dim_size;
      block_num /= dim_size;
      auto is_brc = CheckIsBrc(buffer, block_num, block_size, dim_size, elt_num);
      auto multiple = is_brc ? dim_size : 1;
      multiples.insert(multiples.begin(), multiple);
      elt_num *= dim_size;
    }
  }

  static NodePtr AddValueNode(const ComputeGraphPtr &graph, const NodePtr &node, const GeShape &new_const_shape) {
    ConstGeTensorPtr value;
    GE_ASSERT_TRUE(AttrUtils::GetTensor(node->GetOpDesc(), ATTR_NAME_WEIGHTS, value));
    const auto new_const_tensor = MakeShared<GeTensor>();
    GE_ASSERT_NOTNULL(new_const_tensor);
    new_const_tensor->MutableTensorDesc().Update(new_const_shape, FORMAT_ND, value->GetTensorDesc().GetDataType());
    new_const_tensor->MutableTensorDesc().SetOriginShape(new_const_shape);
    const auto buffer = value->GetData().GetData();
    const auto dtype_size = ge::GetSizeByDataType(value->GetTensorDesc().GetDataType());
    const auto num_elements = new_const_shape.IsScalar() ? 1 : new_const_shape.GetShapeSize();
    new_const_tensor->SetData(buffer, dtype_size * num_elements);
    const auto op_desc = OpDescUtils::CreateConstOpZeroCopy(new_const_tensor);
    GE_ASSERT_NOTNULL(op_desc);
    const auto new_const_node = graph->AddNode(op_desc);
    return new_const_node;
  }

  static NodePtr AddShapeNode(const ComputeGraphPtr &graph, const std::vector<int64_t> &multiples) {
    const auto multiple_tensor = MakeShared<GeTensor>();
    GE_ASSERT_NOTNULL(multiple_tensor);
    auto &tensor_desc = multiple_tensor->MutableTensorDesc();
    const auto multiple_tensor_shape = GeShape(std::vector<int64_t>{static_cast<int64_t>(multiples.size())});
    tensor_desc.Update(multiple_tensor_shape, FORMAT_ND, DT_INT64);
    tensor_desc.SetOriginShape(multiple_tensor_shape);
    multiple_tensor->SetData(PtrToPtr<int64_t, uint8_t>(multiples.data()), multiples.size() * sizeof(int64_t));
    const auto op_desc = OpDescUtils::CreateConstOpZeroCopy(multiple_tensor);
    GE_ASSERT_NOTNULL(op_desc);
    auto multiple_node = graph->AddNode(op_desc);
    return multiple_node;
  }

  static Status DecomposeConst(const NodePtr &node, const GeShape &new_const_shape,
                               const std::vector<int64_t> &tile_multiples) {
    const ComputeGraphPtr &graph = node->GetOwnerComputeGraph();
    GE_ASSERT_NOTNULL(graph);
    const auto new_const_node = AddValueNode(graph, node, new_const_shape);
    GE_ASSERT_NOTNULL(new_const_node);
    GELOGD("value node %s added, shape = [%s]", new_const_node->GetNamePtr(),
           new_const_node->GetOpDesc()->GetOutputDesc(0).GetShape().ToString().c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::CopyInCtrlEdges(node, new_const_node));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::CopyOutCtrlEdges(node, new_const_node));
    bool is_from_constant_folding = false;
    const std::string kAttrName = "_is_from_constant_folding";
    (void)AttrUtils::GetBool(node->GetOpDesc(), kAttrName, is_from_constant_folding);
    (void)AttrUtils::SetBool(new_const_node->GetOpDesc(), kAttrName, is_from_constant_folding);
    const auto multiple_node = AddShapeNode(graph, tile_multiples);
    GE_ASSERT_NOTNULL(multiple_node);
    GELOGD("multiple node %s added, shape = [%s], value = %s", multiple_node->GetNamePtr(),
           multiple_node->GetOpDesc()->GetOutputDesc(0).GetShape().ToString().c_str(),
           ToString(tile_multiples).c_str());
    const auto is_fill = new_const_shape.IsScalar();
    const auto op_type = is_fill ? FILL : TILE;
    const int32_t value_index = is_fill ? 1 : 0;
    const int32_t shape_index = is_fill ? 0 : 1;
    auto tile_op = ge::OperatorFactory::CreateOperator((node->GetName() + "_by_autofuse_pass").c_str(), op_type);
    tile_op.BreakConnect();
    auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(tile_op);
    GE_CHECK_NOTNULL(op_desc);
    *op_desc->MutableInputDesc(shape_index) = multiple_node->GetOpDesc()->GetOutputDesc(0);
    *op_desc->MutableInputDesc(value_index) = new_const_node->GetOpDesc()->GetOutputDesc(0);
    *op_desc->MutableOutputDesc(0) = node->GetOpDesc()->GetOutputDesc(0);
    const auto tile_node = graph->AddNode(op_desc);
    GE_ASSERT_NOTNULL(tile_node);
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(multiple_node->GetOutDataAnchor(0), tile_node->GetInDataAnchor(shape_index)));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(new_const_node->GetOutDataAnchor(0), tile_node->GetInDataAnchor(value_index)));
    GELOGD("calc node %s(%s) added", tile_node->GetNamePtr(), tile_node->GetTypePtr());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeAnchors(tile_node, node, {}, {0}));
    GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(node));
    GELOGD("origin node %s removed", node->GetNamePtr());
    return SUCCESS;
  }

  static Status ResolveNewConstShapeAndTileMultiples(const NodePtr &node, GeShape &new_shape,
                                                     std::vector<int64_t> &multiples) {
    auto op_desc = node->GetOpDesc();
    ConstGeTensorPtr value;
    GE_ASSERT_TRUE(AttrUtils::GetTensor(op_desc, ATTR_NAME_WEIGHTS, value));
    const auto &shape = value->GetTensorDesc().GetShape();
    const auto buffer = value->GetData().GetData();
    const auto dtype_size = ge::GetSizeByDataType(value->GetTensorDesc().GetDataType());
    if (dtype_size == sizeof(uint8_t)) {
      ResolveTileMultiples(buffer, shape, multiples);
    } else if (dtype_size == sizeof(uint16_t)) {
      ResolveTileMultiples(PtrToPtr<uint8_t, uint16_t>(buffer), shape, multiples);
    } else if (dtype_size == sizeof(uint32_t)) {
      ResolveTileMultiples(PtrToPtr<uint8_t, uint32_t>(buffer), shape, multiples);
    } else if (dtype_size == sizeof(uint64_t)) {
      ResolveTileMultiples(PtrToPtr<uint8_t, uint64_t>(buffer), shape, multiples);
    } else {
    }
    GELOGD("multiples = %s", ToString(multiples).c_str());
    GE_ASSERT_EQ(shape.GetDimNum(), multiples.size());
    std::vector<int64_t> new_const_dims = shape.GetDims();
    bool can_brc = true;
    // 先支持高维连续brc场景
    for (size_t dim_index = 0; dim_index < multiples.size(); ++dim_index) {
      const auto dim_size = shape.GetDim(dim_index);
      const auto multiple = multiples[dim_index];
      can_brc = can_brc && ((dim_size == 1) || (multiple > 1));
      if (can_brc) {
        new_const_dims[dim_index] = 1;
      } else {
        multiples[dim_index] = 1;
      }
    }
    // 全1的shape转为标量
    new_shape = (new_const_dims == std::vector<int64_t>(shape.GetDimNum(), 1)) ? GeShape() : GeShape(new_const_dims);
    return SUCCESS;
  }
};

Status DecomposeLargeConstPass::TryDecompose(const NodePtr &node, bool &decomposed) {
  constexpr int64_t kLargeConstThreshold = 1024 * 1024 * 128;
  const auto &op_desc = node->GetOpDesc();
  const auto &shape = op_desc->GetOutputDesc(0).GetShape();
  const auto dtype_size = ge::GetSizeByDataType(op_desc->GetOutputDesc(0).GetDataType());
  GE_CHK_BOOL_RET_SPECIAL_STATUS(dtype_size <= 0, SUCCESS, "skip process node: %s, dtype %s is not supported",
                                 node->GetName().c_str(),
                                 TypeUtils::DataTypeToSerialString(op_desc->GetOutputDesc(0).GetDataType()).c_str());
  const auto need_decompose = ((shape.GetShapeSize() * dtype_size) >= kLargeConstThreshold);
  GELOGD("const node: %s, element_num = %ld, dtype_size = %d, need decompose = %d", node->GetNamePtr(),
         shape.GetShapeSize(), dtype_size, need_decompose);
  if (!need_decompose) {
    return SUCCESS;
  }

  GeShape new_shape;
  std::vector<int64_t> multiples;
  GE_ASSERT_SUCCESS(ResolveNewConstShapeAndTileMultiples(node, new_shape, multiples));
  const auto can_decompose = (new_shape.GetShapeSize() < shape.GetShapeSize());
  GELOGD("const node: %s, shape = [%s], new_shape = [%s], multiples = %s, can_decompose = %d", node->GetNamePtr(),
         shape.ToString().c_str(), new_shape.ToString().c_str(), ToString(multiples).c_str(),
         static_cast<int32_t>(can_decompose));
  if (can_decompose) {
    GE_ASSERT_SUCCESS(DecomposeConst(node, new_shape, multiples));
    decomposed = true;
    GELOGD("const node: %s, decomposed successfully, prev shape = [%s], new_shape = [%s], multiples = %s",
           node->GetNamePtr(), shape.ToString().c_str(), new_shape.ToString().c_str(), ToString(multiples).c_str());
  }
  return SUCCESS;
}

Status DecomposeLargeConstPass::Run(const ComputeGraphPtr &graph) {
  bool need_topo_sort = false;
  for (const auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (NodeUtils::IsConst(*node)) {
      bool decomposed = false;
      GE_ASSERT_SUCCESS(TryDecompose(node, decomposed));
      need_topo_sort = need_topo_sort || decomposed;
    }
  }
  if (need_topo_sort) {
    GE_ASSERT_GRAPH_SUCCESS(graph->TopologicalSorting());
  }
  return SUCCESS;
}
}  // namespace

Status AutoFusePass::Run(ComputeGraphPtr graph) {
  GE_TRACE_START(PreProcess);
  GE_ASSERT_SUCCESS(PreProcess(graph));
  GE_DUMP(graph, "AutoFuser_AfterPreprocess");
  GE_COMPILE_TRACE_TIMESTAMP_END(PreProcess, "AutoFusePass::PreProcess::" + graph->GetName());
  SymbolicShapeInference symbolic_shape_inference;
  GE_TRACE_START(Infer);
  GE_ASSERT_SUCCESS(symbolic_shape_inference.Infer(graph));
  GE_COMPILE_TRACE_TIMESTAMP_END(Infer, "SymbolicShapeInference::Infer::" + graph->GetName());

  auto root_graph = ge::GraphUtils::FindRootGraph(graph);
  GE_ASSERT_NOTNULL(root_graph);
  // 设置context
  ShapeEnvGuarder guarder(root_graph->GetAttrsGroup<ShapeEnvAttr>());

  GE_DUMP(graph, "AutoFuser_BeforeAutoFuse");
  auto autofuse_counter = MakeUnique<AutofuseCounter>();
  GE_ASSERT_NOTNULL(autofuse_counter);
  GE_ASSERT_SUCCESS(LoweringAndCanFuseWithCounter(graph, autofuse_counter.get()));

  GE_ASSERT_SUCCESS(MarkEngineAttrForAutofuseNode(graph));
  // todo: inner attrs 生命周期在自动融合结束时结束，外部只能看到公开的属性
  GE_DUMP(graph, "AutoFuser_AfterAllFuse");

  return SUCCESS;
}

Status AutoFusePass::PreProcess(const ComputeGraphPtr &graph) {
  GE_ASSERT_SUCCESS(DecomposeLargeConstPass::Run(graph));
  return SUCCESS;
}

REG_PASS_OPTION("AutoFusePass").LEVELS(OoLevel::kO3);
}  // namespace ge
 