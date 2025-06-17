/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "infer_shape.h"
#include "common/checker.h"
#include "formats/utils/formats_trans_utils.h"
#include "graph/ge_error_codes.h"
#include "register/kernel_registry.h"
#include "register/op_impl_space_registry.h"
#include "framework/common/debug/ge_log.h"
#include "kernel/kernel_log.h"
#include "runtime/mem.h"
#include "core/debug/kernel_tracing.h"
#include "graph/utils/type_utils.h"
#include "exe_graph/runtime/gert_tensor_data.h"

namespace gert {
namespace kernel {
namespace {
using DfxInputSymbolInfo = ge::graphStatus(*)(const KernelContext *, char *, size_t);
const std::unordered_set<std::string> kAutofuseNodeSet = {"AscBackend", "FusedAscBackend", "AscBackendNoKernelOp"};
void ShapeToStringStream(std::stringstream &ss, const Shape &shape) {
  ss << "[";
  for (size_t j = 0U; j < shape.GetDimNum(); ++j) {
    ss << shape.GetDim(j);
    if (j + 1U < shape.GetDimNum()) {
      ss << ", ";
    }
  }
  ss << "]";
}

void PrintFormatDtypeShape(std::stringstream &ss, ge::Format format, ge::DataType type, const Shape &shape) {
  ss << "[";
  ss << ge::TypeUtils::FormatToSerialString(format) << " ";
  ss << ge::TypeUtils::DataTypeToSerialString(type) << " ";
  ShapeToStringStream(ss, shape);
  ss << "]";
}

bool IsSymbolNode(const KernelContext *context) {
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  GE_ASSERT_NOTNULL(compute_node_info);
  auto node_type = compute_node_info->GetNodeType();
  GE_ASSERT_NOTNULL(node_type);
  return (kAutofuseNodeSet.count(node_type) > 0);
}

std::string PrintInputSymbolInfo(const KernelContext *context) {
  auto input_num = context->GetInputNum();
  // todo 兼容上库，后续修改
  auto has_dfx_info = context->GetInputValue<bool>(input_num - 2);
  if (has_dfx_info) {
    auto input_data_num = context->GetInputValue<size_t>(0U);
    auto all_sym_num = context->GetInputValue<size_t>(input_data_num + 1);
    auto input_symbol_info_func = context->GetInputValue<DfxInputSymbolInfo>(input_data_num + 2);
    GE_ASSERT_NOTNULL(input_symbol_info_func);
    // 使用所有符号的数量预估字符串数量："s1234: 1234,"，每个符号预估长度约12，所以总长度是12乘以符号数量加上一个\0
    size_t size = 12 * all_sym_num + 1;
    char out_symbol_info[size];
    if (input_symbol_info_func(context, out_symbol_info, size) != ge::GRAPH_SUCCESS) {
      return "Symbolic infos: Get symbol info failed.";
    }
    if (out_symbol_info[0] == '\0') {
      return "Symbolic infos: no symbol.";
    }
    return ("Symbolic infos: " + std::string(out_symbol_info));
  } else {
    return "Symbolic infer: symbol is from graph input";
  }
}
} // namespace

std::string PrintNodeType(const KernelContext *context) {
  std::stringstream ss;
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return "compute_node_info is nullptr";
  }
  ss << "node_type[" << compute_node_info->GetNodeType() << "]";
  return ss.str();
}

std::string PrintInputShapeInfo(const KernelContext *const context, const size_t &input_shape_start_index) {
  std::stringstream original_ss;
  std::stringstream storage_ss;
  original_ss << "input original shapes : ";
  storage_ss << "input storage shapes : ";
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return "compute_node_info is nullptr";
  }
  if (context->GetInputNum() < input_shape_start_index) {
    original_ss << "Trace failed, input num < input_shape_start_index, "
                << "context->GetInputNum:" << context->GetInputNum()
                << ", input_shape_start_index:"<< input_shape_start_index;
    return original_ss.str();
  }

  for (size_t i = 0U; i < compute_node_info->GetInputsNum(); ++i) {
    auto td = compute_node_info->GetInputTdInfo(i);
    if (td == nullptr) {
      return "The " + std::to_string(i) + "th's input tensor desc is nullptr";
    }
    auto storage_shape = context->GetInputPointer<StorageShape>(i + input_shape_start_index);
    if (storage_shape == nullptr) {
      return "The " + std::to_string(i) + "th's input storage shape is nullptr";
    }
    PrintFormatDtypeShape(original_ss, td->GetOriginFormat(), td->GetDataType(), storage_shape->GetOriginShape());
    PrintFormatDtypeShape(storage_ss, td->GetStorageFormat(), td->GetDataType(), storage_shape->GetStorageShape());
    if ((i + 1U) < compute_node_info->GetInputsNum()) {
      original_ss << ", ";
      storage_ss << ", ";
    }
  }
  original_ss << ", " << storage_ss.str();
  return original_ss.str();
}

std::string PrintOutputShapeInfo(const KernelContext *const context) {
  std::stringstream original_ss;
  std::stringstream storage_ss;
  original_ss << "output original shapes : ";
  storage_ss << "output storage shapes  : ";
  auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return "compute_node_info is nullptr";
  }
  for (size_t i = 0U; i < compute_node_info->GetOutputsNum(); ++i) {
    auto td = compute_node_info->GetOutputTdInfo(i);
    if (td == nullptr) {
      return "The " + std::to_string(i) + "th's output tensor desc is nullptr";
    }
    auto storage_shape = context->GetOutputPointer<StorageShape>(i);
    if (storage_shape == nullptr) {
      return "The " + std::to_string(i) + "th's output storage shape is nullptr";
    }
    PrintFormatDtypeShape(original_ss, td->GetOriginFormat(),
                          td->GetDataType(), storage_shape->GetOriginShape());
    PrintFormatDtypeShape(storage_ss, td->GetStorageFormat(),
                          td->GetDataType(), storage_shape->GetStorageShape());
    if (i + 1U < compute_node_info->GetOutputsNum()) {
      original_ss << ", ";
      storage_ss << ", ";
    }
  }
  original_ss << ", " << storage_ss.str();
  return original_ss.str();
}

ge::graphStatus FindInferShapeFunc(KernelContext *context) {
  auto node_type = context->GetInputValue<char *>(0);
  auto space_registry = context->GetInputValue<gert::OpImplSpaceRegistry *>(1);
  auto infer_fun_ptr = context->GetOutputPointer<OpImplKernelRegistry::InferShapeKernelFunc>(0);
  if (node_type == nullptr || infer_fun_ptr == nullptr || space_registry == nullptr) {
    KLOGE("Failed to find infer shape kernel, input or output is nullptr");
    return ge::GRAPH_FAILED;
  }

  auto op_funcs = space_registry->GetOpImpl(node_type);
  if ((op_funcs == nullptr) || (op_funcs->infer_shape == nullptr)) {
    KLOGE("Failed to find infer shape kernel, node type %s", node_type);
    return ge::GRAPH_FAILED;
  }
  *infer_fun_ptr = op_funcs->infer_shape;
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(FindInferShapeFunc).RunFunc(FindInferShapeFunc);

/*
 * input: all storage_shapes , op_infershape_fun;
 * output: all storage_shapes
 */
KernelRegistry::KernelFunc GetOpInferShapeFun(const KernelContext *const context) {
  auto input_num = context->GetInputNum();
  if (input_num < 1U) {
    return nullptr;
  }
  return context->GetInputValue<KernelRegistry::KernelFunc>(input_num - 1);
}

std::vector<std::string> InferShapeKernelTrace(const KernelContext *context) {
  auto input_shape_info =
      IsSymbolNode(context) ? PrintInputSymbolInfo(context) : PrintInputShapeInfo(context, 0U);
  return {PrintNodeType(context),
          input_shape_info,
          PrintOutputShapeInfo(context)};
}

ge::graphStatus InferShape(KernelContext *context) {
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  GE_ASSERT_NOTNULL(compute_node_info);
  auto op_infer_fun = GetOpInferShapeFun(context);
  GE_ASSERT_NOTNULL(op_infer_fun);
  auto ret = op_infer_fun(context);
  if (ret != ge::GRAPH_SUCCESS) {
    REPORT_INNER_ERROR("E19999", "InferShape failed, node type %s, name %s, error-code %u",
                       extend_context->GetNodeType(), extend_context->GetNodeName(), ret);
    KLOGE("InferShape failed, node type %s, name %s, error-code %u", extend_context->GetNodeType(),
          extend_context->GetNodeName(), ret);
    return ret;
  }
  ret = TransformAllOutputsShape(compute_node_info, context);
  if (ret != ge::GRAPH_SUCCESS) {
    KLOGE("Failed to trans shape to 5D when infer shape for node %s, type %s, error-code %u",
          extend_context->GetNodeName(), extend_context->GetNodeType(), ret);
    return ret;
  }
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(InferShape).RunFunc(InferShape).OutputsCreator(BuildInferShapeOutputs)
    .TracePrinter(InferShapeKernelTrace);
}  // namespace kernel
}  // namespace gert