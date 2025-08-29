/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "vec_func_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"
#include "../api_call/api_call_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"

namespace {
constexpr size_t kVFMaxLoop = 4U;
constexpr size_t kCommaSpaceLength = 2U;  // 逗号和空格的长度 ", "
}  // namespace

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

namespace {
void ConvertScalar(const std::vector<std::reference_wrapper<const Tensor>> &origin_tensors,
                   std::vector<Tensor> &dst_tensors) {
  for (auto origin_tensor : origin_tensors) {
    const auto& tensor = origin_tensor.get();
    if (tensor.IsConstScalar()) {
      dst_tensors.push_back(tensor);
    }
  }
}
}

Status VfCall::ParseAttr(const ascir::NodeView &node) {
  vf_call_name_ = "VFCall" + node->GetName();
  ge::AscGraph sub_graph("sub_graph");
  GE_ASSERT_SUCCESS(ge::AscGraphUtils::FromComputeGraph(node->GetOwnerComputeGraph(), sub_graph),
                    "Get sub_graph failed, node:%s", node->GetNamePtr());
  return ParseSubGraph(node, sub_graph);
}

Status VfCall::ParseSubGraph(const ascir::NodeView &vf_node, const ascir::ImplGraph &graph) {
  // 从节点上读取sub_graph_name属性
  const std::string *graph_name = ge::AttrUtils::GetStr(vf_node->GetOpDescBarePtr(), "sub_graph_name");
  GE_ASSERT_NOTNULL(graph_name, "Get sub graph name failed, vf node:%s", vf_node->GetNamePtr());
  ge::AscGraph sub_graph("vf_sub_graph");
  GE_ASSERT_SUCCESS(graph.FindSubGraph(*graph_name, sub_graph), "Get sub_graph failed, vf node:%s, sub_graph_name:%s",
                    vf_node->GetNamePtr(), graph_name->c_str());
  GELOGI("VF node:%s, sub_graph_name:%s", vf_node->GetNamePtr(), graph_name->c_str());

  uint32_t max_dtype_size = 0;
  for (auto node : sub_graph.GetAllNodes()) {
    // subgraph上的Load api直接使用Tpipe上保存的UB tensor, 因此vf子图上Data节点的输出Tensor不必保存在tensor manager中.
    if (IsOps<Output>(node) || IsOps<Data>(node) || IsOps<Scalar>(node)) {
      continue;
    }

    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto output_index = ge::ascir::AscTensorUtils::Index(*output);
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);
      std::string scalar_value;

      uint32_t dtype_size = 0;
      std::string dtype_name;
      GE_CHK_STATUS_RET(Tensor::DtypeName(output->attr.dtype, dtype_name), "Codegen get data type:%d failed",
                        static_cast<int32_t>(output->attr.dtype));
      dtype_size = GetSizeByDataType(output->attr.dtype);
      if (dtype_size > max_dtype_size || this->max_dtype_size_ == "") {
        this->max_dtype_size_ = dtype_name;
        max_dtype_size = dtype_size;
      }

      if (IsOps<Scalar>(node)) {
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("value", scalar_value) != ge::GRAPH_SUCCESS) {
          GELOGE(ge::FAILED, "GetAttrValue const value faild");
          return ge::FAILED;
        }
        GELOGI("scalar value %s", scalar_value.c_str());
      }
      MicroApiTensor tensor(*output, dtype_name, scalar_value);
      GE_CHK_STATUS_RET(tensor_mgr_.AddTensor(tensor), "Codegen add tensor failed");
    }
  }
  root_loop_.SetMaxDtypeSize(this->max_dtype_size_);
  // Parse for loop
  return root_loop_.ConstructFromNodes(sub_graph.GetAllNodes(), vf_node);
}

static void ConvertTensors(const std::vector<std::reference_wrapper<const Tensor>> &origin_tensors,
                           std::vector<Tensor> &dst_tensors) {
  for (size_t i = 0; i < origin_tensors.size(); i++) {
    auto tensor = origin_tensors[i].get();
    if(!tensor.IsConstScalar()) {
      dst_tensors.push_back(tensor);
    }
  }
}

static void CreateTensorAddr(const std::vector<Tensor> &tensors, const std::vector<std::string> &ub_offsets,
                             const std::vector<Tensor> &tensors_scalar,
                             std::stringstream &ss) {
  size_t count = ub_offsets.size();
  string dtype_name;
  for (size_t i = 0; i < tensors.size(); i++) {
    Tensor::DtypeName(tensors[i].dtype, dtype_name);
    std::string ub_offset = count == 0 ? "0" : ub_offsets[i];
    ss << "(__local_mem__ " << dtype_name << " *)" << tensors[i] << "[" << ub_offset << "].GetPhyAddr(), ";
  }
  for(const auto& scalar : tensors_scalar) {
    ss << scalar << ", ";
  }
}

static void CreateSingleStridesParamsInfo(const Tensor &tensor, const std::vector<ascir::SizeExpr> &strides,
                                          std::stringstream &ss) {
  size_t stride_size = strides.size();
  size_t start_idx = stride_size <= kVFMaxLoop ? 0 : stride_size - kVFMaxLoop;
  for (; start_idx < stride_size; start_idx++) {
    // 在生成函数体时,能从图上判断出来0和1的stride，这些轴对应的stride信息可以在代码生成时，直接生成到代码中，不需要额外进行传递
    if (strides[start_idx].Simplify() == One || strides[start_idx].Simplify() == Zero) {
      continue;
    }
    ss << "uint32_t " << tensor << "_stride_" << start_idx << ", ";
  }
}

static void CreateSingleStridesInfo(const TPipe &tpipe, const std::vector<ascir::SizeExpr> &strides,
                                    std::stringstream &ss) {
  size_t stride_size = strides.size();
  size_t start_idx = stride_size <= kVFMaxLoop ? 0 : stride_size - kVFMaxLoop;
  for (; start_idx < stride_size; start_idx++) {
    // 在生成函数体时,能从图上判断出来0和1的stride，这些轴对应的stride信息可以在代码生成时，直接生成到代码中，不需要额外进行传递
    auto current_stride = strides[start_idx].Simplify();
    bool current_stride_is_one = (ge::SymbolicUtils::StaticCheckEq(current_stride,
                                  ge::sym::kSymbolOne) == ge::TriBool::kTrue);
    bool current_stride_is_zero = (ge::SymbolicUtils::StaticCheckEq(current_stride,
                                   ge::sym::kSymbolZero) == ge::TriBool::kTrue);
    if (current_stride_is_one || current_stride_is_zero) {
      continue;
    }
    ss << tpipe.tiler.Size(strides[start_idx]) << ", ";
  }
}

static void ParamPostProcess(std::stringstream &ss) {
  if (ss.str().length() < kCommaSpaceLength) {
    return;
  }
  std::string str = ss.str();
  if (str.substr(str.length() - kCommaSpaceLength) == ", ") {
    str = str.substr(0, str.length() - kCommaSpaceLength);
    ss.str("");
    ss << str;
  }
  return;
}

static void CreateDimAndStrideParmas(const TPipe &tpipe, const VectorizedAixsLoopMergeStatus &merge_info,
                                     std::stringstream &ss) {
  // 生成输入dims
  size_t dim_size = merge_info.merge_repeats_str.size();
  size_t start_idx = dim_size <= kVFMaxLoop ? 0 : dim_size - kVFMaxLoop;
  for (; start_idx < dim_size; start_idx++) {
    ss << merge_info.merge_repeats_str[start_idx] << ", ";
  }
  // 生成output stride
  for (size_t i = 0; i < merge_info.outputs_strides.size(); i++) {
    CreateSingleStridesInfo(tpipe, merge_info.outputs_strides[i], ss);
  }
  // 生成input stride
  for (size_t i = 0; i < merge_info.inputs_strides.size(); i++) {
    CreateSingleStridesInfo(tpipe, merge_info.inputs_strides[i], ss);
  }
  ParamPostProcess(ss);
}

static void CreateVFCallDimAndStrideParmas(const std::vector<Tensor> &inputs, const std::vector<Tensor> &inputs_scalar,
                                           const std::vector<Tensor> &outputs,
                                           const VectorizedAixsLoopMergeStatus &merge_info, std::stringstream &ss) {
  string dtype_name;
  for (size_t i = 0; i < outputs.size(); i++) {
    Tensor::DtypeName(outputs[i].dtype, dtype_name);
    ss << "__local_mem__ " << dtype_name << " *" << outputs[i] << "_addr" << ", ";
  }

  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor::DtypeName(inputs[i].dtype, dtype_name);
    ss << "__local_mem__ " << dtype_name << " *" << inputs[i] << "_addr" << ", ";
  }

  for (const auto &in_scalar : inputs_scalar) {
    Tensor::DtypeName(in_scalar.dtype, dtype_name);
    ss << dtype_name << " " << in_scalar << ", ";
  }

  size_t dim_size = merge_info.merge_repeats_str.size();
  size_t start_idx = dim_size <= kVFMaxLoop ? 0 : dim_size - kVFMaxLoop;
  for (; start_idx < dim_size; start_idx++) {
    ss << "uint32_t output_dims_" << start_idx << ", ";
  }
  // 生成output stride 参数
  for (size_t i = 0; i < merge_info.outputs_strides.size(); i++) {
    CreateSingleStridesParamsInfo(outputs[i], merge_info.outputs_strides[i], ss);
  }
  // 生成input stride 参数
  for (size_t i = 0; i < merge_info.inputs_strides.size(); i++) {
    CreateSingleStridesParamsInfo(inputs[i], merge_info.inputs_strides[i], ss);
  }
  ParamPostProcess(ss);
}

static void GetOuterForStride(const std::vector<std::vector<ascir::SizeExpr>> &origin_strides,
                              std::vector<std::vector<ascir::SizeExpr>> &target_strides) {
  for (size_t i = 0; i < origin_strides.size(); i++) {
    std::vector<ascir::SizeExpr> strides(origin_strides[i].begin(), origin_strides[i].end() - kVFMaxLoop);
    target_strides.emplace_back(strides);
  }
}

static void GetOuterForOffset(const TPipe &tpipe, const std::vector<std::vector<ascir::SizeExpr>> &strides,
                              std::vector<std::string> &outer_offsets) {
  for (size_t i = 0; i < strides.size(); i++) {
    std::string offset = CalcInnerOffset(tpipe, strides[i]);
    outer_offsets.emplace_back(offset);
  }
}

static void CreateVFCall(const TPipe &tpipe, const std::string &vf_call_name, const std::vector<Tensor> &inputs,
                         const std::vector<Tensor> &outputs, const std::vector<std::string> &input_ub_offsets,
                         const std::vector<std::string> &output_ub_offsets, const std::vector<Tensor> &tensors_scalar,
                         const VectorizedAixsLoopMergeStatus &merge_info, std::stringstream &ss) {
  ss << vf_call_name << "(";
  CreateTensorAddr(outputs, output_ub_offsets, {}, ss);
  CreateTensorAddr(inputs, input_ub_offsets, tensors_scalar, ss);
  CreateDimAndStrideParmas(tpipe, merge_info, ss);
  ss << ");" << std::endl;
}

static void CreateOuterForVFCall(const TPipe &tpipe, const std::string &vf_call_name, const std::vector<Tensor> &inputs,
                                 const std::vector<Tensor> &outputs, const std::vector<Tensor> &tensors_scalar,
                                 const VectorizedAixsLoopMergeStatus &merge_info, std::stringstream &ss) {
  std::vector<std::string> repeats(merge_info.merge_repeats_str.begin(),
                                   merge_info.merge_repeats_str.end() - kVFMaxLoop);
  std::vector<std::vector<ascir::SizeExpr>> inputs_strides;
  std::vector<std::vector<ascir::SizeExpr>> outputs_strides;
  std::vector<std::string> inputs_ub_offsets;
  std::vector<std::string> outputs_ub_offsets;
  GetOuterForStride(merge_info.inputs_strides, inputs_strides);
  GetOuterForStride(merge_info.outputs_strides, outputs_strides);
  GetOuterForOffset(tpipe, inputs_strides, inputs_ub_offsets);
  GetOuterForOffset(tpipe, outputs_strides, outputs_ub_offsets);
  std::stringstream ss1;
  CreateVFCall(tpipe, vf_call_name, inputs, outputs, inputs_ub_offsets, outputs_ub_offsets, tensors_scalar, merge_info, ss1);
  CreateComputeNodeOuterFor(repeats, ss1, ss, 0);
}

static void GetVFCallSignature(const TPipe &tpipe, const std::vector<Tensor> &inputs,
                               const std::vector<Tensor> &inputs_scalar,
                               const std::vector<Tensor> &outputs, const std::string &vf_call_name,
                               std::stringstream &ss) {
  VectorizedAixsLoopMergeStatus merge_info;
  (void)GenerateVectorizedAixsMergeStatus(inputs, outputs, merge_info, tpipe);
  ss << "\ninline __aicore__ void " << vf_call_name << "(";
  CreateVFCallDimAndStrideParmas(inputs, inputs_scalar, outputs, merge_info, ss);
  ss << ")" << std::endl;
}

static void GetVFCallFuncBody(const std::string &params, const std::string &vf_body, std::stringstream &ss) {
  ss << "{" << std::endl;
  ss << params << std::endl;
  ss << "  __VEC_SCOPE__\n";
  ss << "  {\n";
  ss << vf_body << std::endl;
  ss << "  }\n";
  ss << "}\n" << std::endl;
}

Status VfCall::GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const {
  // func signature
  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  std::vector<Tensor> scalar_inputs;
  ConvertTensors(input_tensors, ub_inputs);
  ConvertScalar(input_tensors, scalar_inputs);
  ConvertTensors(output_tensors, ub_outputs);
  GetVFCallSignature(tpipe, ub_inputs, scalar_inputs, ub_outputs, vf_call_name_, ss);
  VectorizedAixsLoopMergeStatus merge_info;
  (void)GenerateVectorizedAixsMergeStatus(ub_inputs, ub_outputs, merge_info, tpipe);

  // func body
  std::stringstream params;
  std::stringstream vf_body;
  params << "  // Prepare parameters\n";
  int32_t stride_depth = static_cast<int32_t>(merge_info.outputs_strides[0].size()) - 1;
  params << "  constexpr static uint32_t VECTOR_LENGTH = AscendC::GetVecLen();\n";
  params << "  constexpr static uint32_t SIZE_OF_DTYPE = sizeof(" << max_dtype_size_ << ");\n";
  params << "  constexpr static uint32_t ELEMENT_PER_VECTOR_LENGTH = VECTOR_LENGTH / SIZE_OF_DTYPE;\n";
  if (stride_depth < 0) {
    params << "  uint32_t element_count = 1;\n";
  } else {
    params << "  uint32_t element_count = static_cast<uint32_t>(" << "output_dims_" << stride_depth << ");\n";
  }
  params << "  uint16_t loop_times = static_cast<uint16_t>((element_count + ELEMENT_PER_VECTOR_LENGTH - 1) / "
            "ELEMENT_PER_VECTOR_LENGTH);\n";

  vf_body << "    // VF Body\n";
  for (size_t i = 0; i < ub_outputs.size(); i++) {
    std::string dtype_name;
    Tensor::DtypeName(ub_outputs[i].dtype, dtype_name);
    vf_body << "    " << "__local_mem__ " << dtype_name << " *" << ub_outputs[i] << " = "
            << "(__local_mem__ " << dtype_name << " *)" << ub_outputs[i] << "_addr" << ";\n";
  }
  for (size_t i = 0; i < ub_inputs.size(); i++) {
    std::string dtype_name;
    Tensor::DtypeName(ub_inputs[i].dtype, dtype_name);
    vf_body << "    " << "__local_mem__ " << dtype_name << " *" << ub_inputs[i] << " = "
            << "(__local_mem__ " << dtype_name << " *)" << ub_inputs[i] << "_addr" << ";\n";
  }
  std::string reg_tensor_def;
  tensor_mgr_.GenerateVreg(reg_tensor_def);
  vf_body << reg_tensor_def;

  // define preg_main and preg_vl1
  vf_body << "\nAscendC::MicroAPI::MaskReg preg_main = AscendC::MicroAPI::CreateMask<" << max_dtype_size_
          << ", AscendC::MicroAPI::MaskPattern::ALL>();\n";
  vf_body << "AscendC::MicroAPI::MaskReg preg_vl1 = AscendC::MicroAPI::CreateMask<" << max_dtype_size_
          << ", AscendC::MicroAPI::MaskPattern::VL1>();\n";

  std::string loop_body;
  std::string loop_size;
  root_loop_.Generate(tpipe, tensor_mgr_, stride_depth, loop_body, loop_size);
  params << std::endl << loop_size << std::endl;
  vf_body << std::endl << loop_body << std::endl;
  GetVFCallFuncBody(params.str(), vf_body.str(), ss);

  return ge::SUCCESS;
}

Status VfCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
  // 合轴信息只会在子图内部体现，不会在原图上体现
  // 对于broadcast inline场景, 需要再合轴后对ApiParams中的repeats和strides做排序
  VectorizedAixsLoopMergeStatus merge_info;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  std::vector<Tensor> tensors_scalar;
  ConvertTensors(inputs, ub_inputs);
  ConvertScalar(inputs, tensors_scalar);
  ConvertTensors(outputs, ub_outputs);
  bool status = GenerateVectorizedAixsMergeStatus(ub_inputs, ub_outputs, merge_info, tpipe);
  GE_ASSERT_TRUE(status, "GenerateVectorizedAixsMergeStatus failed");

  std::stringstream ss;
  size_t loop_num = merge_info.merge_repeats_str.size();
  if (loop_num <= kVFMaxLoop) {
    std::vector<std::string> inputs_ub_offsets = {};
    std::vector<std::string> outputs_ub_offsets = {};
    CreateVFCall(tpipe, vf_call_name_, ub_inputs, ub_outputs, inputs_ub_offsets, outputs_ub_offsets, tensors_scalar,
                 merge_info, ss);
  } else {
    CreateOuterForVFCall(tpipe, vf_call_name_, ub_inputs, ub_outputs, tensors_scalar, merge_info, ss);
  }
  result = ss.str();
  return ge::SUCCESS;
}

VfCall::~VfCall() {
  root_loop_.Destruct();
}

static ApiCallRegister<VfCall> register_vf_api_call("VfCall");
}  // namespace codegen