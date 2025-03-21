/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "autofuse_node_converter.h"

#include "common/ge_common/debug/ge_log.h"
#include "exe_graph/lowering/lowering_definitions.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_builder/bg_infer_shape.h"
#include "graph_builder/bg_memory.h"
#include "graph_builder/bg_tensor.h"
#include "graph_builder/converter_checker.h"
#include "lowering/placement/placed_lowering_result.h"
#include "engine/aicore/fe_rt2_common.h"
#include "engine/aicore/graph_builder/bg_aicore_memory.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "exe_graph/lowering/frame_selector.h"
#include "aicore_compile_results.h"
#include "bg_kernel_launch.h"
#include "aicore_node_converter.h"
#include "node_converter_utils.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "graph_builder/bg_tiling.h"
#include "graph_builder/bg_platform.h"

namespace gert {
namespace {
constexpr char const *kAutofuseLoweringFunc = "kAutoFuseLoweringFunc";
inline std::string BuildDlsymFuncName(const std::string& func_name, const ge::NodePtr &node) {
    return node->GetName() + "_AutoFuseProcHandle_" + func_name;
}

bg::ValueHolderPtr DlsymFunctionFromHandles(const ge::NodePtr &node,
                                            const std::string &function_name,
                                            LoweringGlobalData *global_data,
                                            const bg::ValueHolderPtr &so_handle) {
  auto builder = [&function_name, &so_handle]() -> bg::ValueHolderPtr {
    auto function_name_holder = bg::ValueHolder::CreateConst(function_name.c_str(),
        function_name.size() + 1, true);
    return bg::ValueHolder::CreateSingleDataOutput("DlsymFunctionFromHandles",
            {function_name_holder, so_handle});
  };
  return global_data->GetOrCreateUniqueValueHolder(BuildDlsymFuncName(function_name, node), builder);
}

std::vector<bg::ValueHolderPtr> GetInputDataShape(LoweringGlobalData *global_data) {
  std::vector<bg::ValueHolderPtr> input_data_shape_holders;
  size_t index = 0UL;
  // 按照索引获取输入的shape
  while (true) {
    const std::string input_shape_name = "data_input_shape_" + std::to_string(index);
    const auto data_shape_holder = global_data->GetUniqueValueHolder(input_shape_name);
    if (data_shape_holder == nullptr) {
      break;
    }
    input_data_shape_holders.emplace_back(data_shape_holder);
    index++;
  }
  return input_data_shape_holders;
}

bg::ValueHolderPtr DlopenSoHandles(const std::string &so_path,
    const std::string &value_holder_name, LoweringGlobalData *global_data) {
  auto builder = [&so_path]() -> bg::ValueHolderPtr {
    const auto result = bg::FrameSelector::OnInitRoot(
        [&so_path]() -> std::vector<bg::ValueHolderPtr> {
        auto so_path_holder = bg::ValueHolder::CreateConst(so_path.c_str(), so_path.size() + 1, true);
        auto so_handle = bg::ValueHolder::CreateSingleDataOutput("DlopenSoHandles", {so_path_holder});
        auto so_handle_guarder = bg::ValueHolder::CreateVoidGuarder("DlcloseSoHandles", so_handle, {});
        return {so_handle};
    });
    if (result.empty()) {
      return nullptr;
    }
    return result.front();
  };
  return global_data->GetOrCreateUniqueValueHolder(value_holder_name, builder);
}

bg::ValueHolderPtr AutofuseLaunch(const ge::NodePtr &node,
                                  const LowerInput &lower_input,
                                  const std::vector<bg::ValueHolderPtr> &tiling_results,
                                  const domi::TaskDef *task_def,
                                  const std::vector<bg::ValueHolderPtr> &output_shapes,
                                  const std::vector<bg::DevMemValueHolderPtr> &output_addrs,
                                  const bg::DevMemValueHolderPtr& workspace_addr) {
  auto global_data = lower_input.global_data;
  // sink bin
  auto node_bin = SinkBinForAicore(node, global_data->FindCompiledResult(node));
  // shapebuffer_addr
  auto shapebuffer_addr = bg::AllocShapeBufferMem(kOnDeviceHbm, node, *(global_data));
  // get qos info
  bg::ValueHolderPtr qos = nullptr;
  if (GetQosInfo(node, qos) != ge::SUCCESS) {
    return {};
  }
  auto node_info = task_def->kernel_with_handle().node_info() + "/";
  auto node_info_holder = bg::ValueHolder::CreateConst(node_info.c_str(), node_info.size() + 1, true);
  DfxExeArg dfx_exe_arg = GetOpDfxExeArg(node);
  auto dfx_holder = bg::ValueHolder::CreateConst(&dfx_exe_arg, sizeof(dfx_exe_arg));
  auto launch_arg_ref = bg::LaunchKernelWithHandle(
      {
          global_data->GetStream(),
          node_bin,
          tiling_results[static_cast<size_t>(TilingContext::kOutputBlockDim)],
          tiling_results[TilingContext::kOutputScheduleMode],
          tiling_results[TilingContext::kOutputLocalMemorySize],
          workspace_addr,
          shapebuffer_addr,
          qos,
          lower_input.input_shapes,
          output_shapes,
          node,
          global_data,
          dfx_holder,
          tiling_results[static_cast<size_t>(kernel::TilingExOutputIndex::kRtArg)],
      },
      tiling_results[TilingContext::kOutputTilingKey],
      node_info_holder,
      lower_input.input_addrs,
      output_addrs);
  FE_ASSERT_NOTNULL(launch_arg_ref);
  return launch_arg_ref;
}

ge::graphStatus BuildAutoFuseProcHandle(const ge::NodePtr &node, LoweringGlobalData *global_data) {
  // dlopen autofuse.so
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  std::string autofuse_so_path;
  (void)ge::AttrUtils::GetStr(op_desc, "bin_file_path", autofuse_so_path);
  GE_ASSERT_TRUE(!autofuse_so_path.empty());
  const std::string value_holder_name = "AutofuseHandles_" + op_desc->GetName();
  auto autofuse_handles = DlopenSoHandles(autofuse_so_path, value_holder_name, global_data);

  // 打开函数
  (void)DlsymFunctionFromHandles(node, "InferShape", global_data, autofuse_handles);
  (void)DlsymFunctionFromHandles(node, "TilingFunc", global_data, autofuse_handles);
  return ge::GRAPH_SUCCESS;
}
}

LowerResult LoweringAutofuseNode(const ge::NodePtr &node, const LowerInput &lower_input) {
  LOWER_REQUIRE_NOTNULL(node);
  GELOGD("Begin to do lowering for autofuse node[%s, %s].", node->GetNamePtr(), node->GetTypePtr());
  LOWER_REQUIRE_HYPER_SUCCESS(CheckLowerInput(lower_input));

  auto global_data = lower_input.global_data;
  LOWER_REQUIRE_NOTNULL(global_data);
  auto compile_result = global_data->FindCompiledResult(node);
  const domi::TaskDef *task_def = GetTaskDef(node, compile_result, TaskDefType::kAICore);
  if (task_def == nullptr) {
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Not autofuse find AI core task def")),
            {}, {}, {}};
  }
  LOWER_REQUIRE_GRAPH_SUCCESS(BuildAutoFuseProcHandle(node, global_data));
  // infershape
  const auto input_data_shape_handlers = GetInputDataShape(global_data);
  auto output_shapes = bg::InferStorageShape(node, input_data_shape_handlers, *global_data);
  auto output_sizes = bg::CalcTensorSize(node, output_shapes);
  auto output_addrs = bg::AllocOutputMemory(kOnDeviceHbm, node, output_sizes,
                                            lower_input.input_addrs, *(global_data));
  // tiling
  auto platform_info = bg::AppendCoreTypeToPlatform(node, global_data);
  auto launch_arg = bg::AllocRtArg(node, task_def->kernel_with_handle(), bg::kMaxTilingSize);
  CONVERTER_CHECK_HOLDERS_ALL_OK(launch_arg, static_cast<size_t>(AllocLaunchArgOutputs::kNum));
  auto tiling_results = bg::Tiling(node, input_data_shape_handlers, output_shapes,
                                   {platform_info,
                                    *global_data,
                                    launch_arg[static_cast<size_t>(AllocLaunchArgOutputs::kRtArg)]});
  CONVERTER_CHECK_HOLDERS_ALL_OK(tiling_results, static_cast<size_t>(kernel::TilingExOutputIndex::kNum));

  // launch
  auto workspace_addr = bg::AllocWorkspaceMem(kOnDeviceHbm,
                                              tiling_results[static_cast<size_t>(TilingContext::kOutputWorkspace)],
                                              *global_data);
  auto launch_arg_ref = AutofuseLaunch(node, lower_input, tiling_results,
                                       task_def, output_shapes, output_addrs, workspace_addr);
  for (size_t i = 0; i < lower_input.input_addrs.size(); ++i) {
    auto guarder = lower_input.input_addrs[i]->GetGuarder();
    if (guarder != nullptr) {
      GE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(launch_arg_ref, guarder));
    }
  }
  auto free_workspace_holder = bg::FreeWorkspaceMem(kOnDeviceHbm, workspace_addr);
  GE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(launch_arg_ref, free_workspace_holder));
  return {HyperStatus::Success(), {launch_arg_ref}, output_shapes, output_addrs};
}

REGISTER_NODE_CONVERTER_PLACEMENT(kAutofuseLoweringFunc, kOnDeviceHbm, LoweringAutofuseNode);
}
