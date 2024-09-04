/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cann_profiler.h"
#include "runtime/model_v2_executor.h"
#include "core/builder/node_types.h"
#include "graph/def_types.h"
#include "runtime/dev.h"
#include "exe_graph/lowering/exe_graph_attrs.h"
#include "graph/debug/ge_attr_define.h"
#include "exe_graph/lowering/lowering_definitions.h"
#include "lowering/placement/placed_lowering_result.h"
#include "lowering/pass_changed_kernels_info.h"
#include "graph/load/model_manager/davinci_model.h"
#include "subscriber/subscriber_utils.h"
#include "core/utils/executor_utils.h"
#include "exe_graph/lowering/value_holder_utils.h"

namespace gert {
namespace {
constexpr int64_t kInvalidIterNum = std::numeric_limits<int64_t>::max();
constexpr uint32_t kStartTag = 0UL;
constexpr uint32_t kEndTag = 1UL;
constexpr uint32_t kInvalidModelId = 0xFFFFFFFFU;
constexpr uint32_t kDefaultContextId = 0xFFFFFFFFU;
constexpr const char *kStepTagName = "step_info";
constexpr const char *kInvalidGraphName = "Invalid";
constexpr const char *kTaskTagName = "task_desc_info";
constexpr const char *kTensorTagName = "tensor_data_info";
constexpr const char *kUnknownNodeName = "UnknownNodeName";
constexpr const char *kDynShapeOpExecuteData = "dynamic_op_execute";

bool IsUnkownShape(const ge::OpDescPtr &op_desc) {
  for (const auto &out_tensor : op_desc->GetAllOutputsDescPtr()) {
    if ((out_tensor != nullptr) && out_tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }
  for (const auto &in_tensor : op_desc->GetAllInputsDescPtr()) {
    if ((in_tensor != nullptr) && in_tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }
  return false;
}

bool IsDavinciModelCreate(const std::string &kernel_type) {
  return kernel_type == "DavinciModelCreate";
}

void InitProfTensorData(const ComputeNodeInfo *compute_node_info, const size_t index, MsprofGeTensorData &tensor_data) {
  const auto initTensorDesc = [&tensor_data](const MsprofGeTensorType tensor_type, const CompileTimeTensorDesc *td) {
    if (td == nullptr) {
      return;
    }
    tensor_data.tensorType = static_cast<uint32_t>(tensor_type);

    // when enum Format is changed, profiling analyze needs to be synchronized
    tensor_data.format = static_cast<uint32_t>(td->GetStorageFormat());

    // when enum DataType is changed, profiling analyze needs to be synchronized
    const ge::DataType data_type = td->GetDataType();
    tensor_data.dataType = (static_cast<uint32_t>(data_type) < static_cast<uint32_t>(ge::DT_MAX))
                               ? static_cast<uint32_t>(data_type)
                               : static_cast<uint32_t>(ge::DT_UNDEFINED);
  };

  const size_t input_size = compute_node_info->GetInputsNum();
  if (index < input_size) {
    // when current index is smaller than input_size, build tensor by input tensor
    initTensorDesc(MSPROF_GE_TENSOR_TYPE_INPUT, compute_node_info->GetInputTdInfo(index));
  } else {
    // when current index is bigger than input_size, build tensor by output tensor, use index - input_size as
    // index of output tensor
    initTensorDesc(MSPROF_GE_TENSOR_TYPE_OUTPUT, compute_node_info->GetOutputTdInfo(index - input_size));
  }
}

void InitTensorInfo(const ComputeNodeInfo *compute_node_info,
                    std::vector<MsprofGeProfTensorDataWrapper> &tensor_info_wrappers) {
  auto total_num = compute_node_info->GetInputsNum() + compute_node_info->GetOutputsNum();
  GELOGD("[Cann Profiling] Node name is %s, node type is %s, tensor size is %zu", compute_node_info->GetNodeName(),
         compute_node_info->GetNodeType(), total_num);
  const size_t index = total_num / static_cast<size_t>(MSPROF_GE_TENSOR_DATA_NUM);
  for (size_t j = 0UL; j < index; ++j) {
    MsprofGeProfTensorDataWrapper tensor_info_wrapper{};
    tensor_info_wrapper.tensor_info.tensorNum = static_cast<uint32_t>(MSPROF_GE_TENSOR_DATA_NUM);
    for (size_t k = 0UL; k < static_cast<size_t>(MSPROF_GE_TENSOR_DATA_NUM); ++k) {
      MsprofGeTensorData &tensor_data = tensor_info_wrapper.tensor_info.tensorData[k];
      const size_t tensor_index = (j * static_cast<size_t>(MSPROF_GE_TENSOR_DATA_NUM)) + k;
      InitProfTensorData(compute_node_info, tensor_index, tensor_data);
    }
    tensor_info_wrappers.emplace_back(tensor_info_wrapper);
  }

  const size_t remain_index = total_num % static_cast<size_t>(MSPROF_GE_TENSOR_DATA_NUM);
  if (remain_index == 0UL) {
    return;
  }
  MsprofGeProfTensorDataWrapper tensor_info_wrapper{};
  tensor_info_wrapper.tensor_info.tensorNum = remain_index;
  for (size_t j = 0U; j < remain_index; ++j) {
    MsprofGeTensorData &tensor_data = tensor_info_wrapper.tensor_info.tensorData[j];
    const size_t tensor_index = (index * static_cast<size_t>(MSPROF_GE_TENSOR_DATA_NUM)) + j;
    InitProfTensorData(compute_node_info, tensor_index, tensor_data);
  }
  tensor_info_wrappers.emplace_back(tensor_info_wrapper);
}

bool IsSingleOpScene(const ge::ComputeGraphPtr &compute_graph) {
  if (compute_graph == nullptr) {
    GELOGD("[Cann Profiling] compute_graph is nullptr.");
    return false;
  }
  bool is_single_op = false;
  if (ge::AttrUtils::GetBool(compute_graph, ge::ATTR_SINGLE_OP_SCENE, is_single_op)) {
    return is_single_op;
  }
  GELOGD("[Cann Profiling] There is no ATTR_SINGLE_OP_SCENE for graph:%s. Start search all node.",
         compute_graph->GetName().c_str());
  for (const auto node : compute_graph->GetAllNodesPtr()) {
    GE_ASSERT_NOTNULL(node, "Node is empty in root graph");
    if (ge::AttrUtils::GetBool(node->GetOpDescBarePtr(), ge::ATTR_SINGLE_OP_SCENE, is_single_op)) {
      return is_single_op;
    }
  }
  return is_single_op;
}

KernelNameAndIdx GetKernelNameAndIdxAfterPass(const ge::OpDesc *op_desc, const KernelNameAndIdx &kernel_name_and_idx) {
  auto pass_changed_info = op_desc->TryGetExtAttr(kPassChangedInfo, PassChangedKernels{});
  for (auto &pass_changed_kernel : pass_changed_info.pass_changed_kernels) {
    if (kernel_name_and_idx == pass_changed_kernel.first) {
      return pass_changed_kernel.second;
    }
  }
  return kernel_name_and_idx;
}
}  // namespace

void MsprofGeProfTensorDataWrapper::FillShapeInfo() {
  for (size_t i = 0UL; i < tensor_info.tensorNum; ++i) {
    if (i >= shapes.size() || shapes[i] == nullptr) {
      continue;
    }
    const auto storage_shape = shapes[i]->GetPointer<StorageShape>();
    if (storage_shape == nullptr) {
      continue;
    }
    const auto shape = storage_shape->GetStorageShape();
    const auto dim_num = shape.GetDimNum();
    if (dim_num < static_cast<uint64_t>(MSPROF_GE_TENSOR_DATA_SHAPE_LEN)) {
      for (size_t j = 0UL; j < dim_num; ++j) {
        tensor_info.tensorData[i].shape[j] = static_cast<uint32_t>(shape.GetDim(j));
      }
      tensor_info.tensorData[i].shape[dim_num] = 0U;
    } else {
      for (size_t j = 0UL; j < static_cast<uint64_t>(MSPROF_GE_TENSOR_DATA_SHAPE_LEN); ++j) {
        tensor_info.tensorData[i].shape[j] = static_cast<uint32_t>(shape.GetDim(j));
      }
    }
  }
}

CannProfiler::CannProfiler(const std::shared_ptr<const SubscriberExtendInfo> &extend_info)
    : extend_info_(extend_info) {
  if ((extend_info_ != nullptr) && (extend_info_->executor != nullptr) && IsEnabled(ProfilingType::kDevice)) {
    InitForCannDevice();
  }

  if ((extend_info_ != nullptr) && (extend_info_->executor != nullptr) && IsEnabled(ProfilingType::kCannHost)) {
    InitForCannHost();
  }
}

Chain *CannProfiler::InitOutputChainFromEquivalentDataEdges(
    const bg::ValueHolderPtr &out_shape, std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes) {
  if (out_shape == nullptr) {
    return nullptr;
  }
  auto name_and_idx =
      GetKernelNameAndIdxAfterPass(bg::ValueHolderUtils::GetNodeOpDescBarePtr(out_shape),
                                   {bg::ValueHolderUtils::GetNodeName(out_shape), out_shape->GetOutIndex()});
  ge::FastNode *node = nullptr;
  const auto &iter = kernel_names_2_exe_nodes.find(name_and_idx.kernel_name);
  if (iter != kernel_names_2_exe_nodes.cend()) {
    node = iter->second;
  } else {
    auto exe_graph = extend_info_->exe_graph;
    const auto exe_node = SubscriberUtils::FindNodeFromExeGraph(exe_graph.get(), name_and_idx.kernel_name);
    (void)kernel_names_2_exe_nodes.emplace(std::pair<std::string, ge::FastNode *>(name_and_idx.kernel_name, exe_node));
  }
  if (node == nullptr) {
    GELOGW("[Cann profiling] Can not find node %s", name_and_idx.kernel_name.c_str());
    return nullptr;
  }
  GE_ASSERT_NOTNULL(node->GetExtendInfo());
  const auto symbol = node->GetExtendInfo()->GetOutputSymbol(name_and_idx.idx);
  GE_ASSERT_TRUE(symbol != ge::kInvalidSymbol,
                 "[Cann Profiling] Can not find out kernel [%s] from equivalent data edges.", node->GetNamePtr());
  const auto value_iter = extend_info_->symbols_to_value.find(symbol);
  GE_ASSERT_TRUE(value_iter != extend_info_->symbols_to_value.end(),
                 "[Cann Profiling] Can not find out kernel [%s] from symbol to values.", node->GetNamePtr());
  return reinterpret_cast<Chain *>(value_iter->second);
}

void CannProfiler::InitShapes() {
  for (auto &name_hashes_to_tensor_info_wrappers : name_hashes_to_tensor_infos_) {
    const auto input_iter = name_hashes_to_input_shapes_.find(name_hashes_to_tensor_info_wrappers.first);
    if (input_iter == name_hashes_to_input_shapes_.cend()) {
      continue;
    }
    const auto output_iter = name_hashes_to_output_shapes_.find(name_hashes_to_tensor_info_wrappers.first);
    if (output_iter == name_hashes_to_output_shapes_.cend()) {
      continue;
    }
    size_t tensor_count = 0UL;
    std::for_each(name_hashes_to_tensor_info_wrappers.second.begin(), name_hashes_to_tensor_info_wrappers.second.end(),
                  [&tensor_count](const MsprofGeProfTensorDataWrapper &tensor_info_wrapper) {
                    tensor_count += tensor_info_wrapper.tensor_info.tensorNum;
                  });

    if ((input_iter->second.size() + output_iter->second.size()) != tensor_count) {
      GELOGW("[Cann Profiling] shape size [%zu] does not equal to tensor size [%zu].",
             input_iter->second.size() + output_iter->second.size(), tensor_count);
      continue;
    }
    for (size_t i = 0UL; i < input_iter->second.size(); ++i) {
      auto tensor_idx = i / (static_cast<uint64_t>(MSPROF_GE_TENSOR_DATA_NUM));
      name_hashes_to_tensor_info_wrappers.second[tensor_idx].shapes.emplace_back(input_iter->second[i]);
    }
    for (size_t i = 0UL; i < output_iter->second.size(); ++i) {
      auto tensor_idx = (i + input_iter->second.size()) / (static_cast<uint64_t>(MSPROF_GE_TENSOR_DATA_NUM));
      name_hashes_to_tensor_info_wrappers.second[tensor_idx].shapes.emplace_back(output_iter->second[i]);
    }
  }
}

void CannProfiler::InitTaskInfo(const ge::ComputeGraphPtr &compute_graph, const ExtendedKernelContext *extend_context,
                                const ProfExtendInfo &prof_extend_info, MsprofGeProfTaskData &task_info) const {
  GELOGI("[Cann Profiling] Init task info.");
  MsprofMixData op_name{};
  op_name.type = static_cast<uint8_t>(MSPROF_MIX_DATA_HASH_ID);
  op_name.data.hashId = prof_extend_info.node_name_idx;
  task_info.opName = op_name;
  MsprofGeOpType op_type{};
  op_type.type = static_cast<uint8_t>(MSPROF_MIX_DATA_HASH_ID);
  std::string node_name;
  if (extend_context == nullptr) {
    node_name = kUnknownNodeName;
  } else {
    node_name = extend_context->GetNodeName();
  }
  op_type.data.hashId = prof_extend_info.node_type_idx;
  task_info.opType = op_type;
  auto node = compute_graph->FindNode(node_name);
  task_info.shapeType = ((node != nullptr) && IsUnkownShape(node->GetOpDesc())) ? MSPROF_GE_SHAPE_TYPE_DYNAMIC
                                                                                : MSPROF_GE_SHAPE_TYPE_STATIC;
  // todo model id needs to be modified
  task_info.modelId = model_identity_;
  task_info.contextId = kDefaultContextId;
}

ge::Status CannProfiler::InitOutputShapeInfo(ge::NodePtr &node, std::vector<Chain *> &output_shapes,
                                             std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes) {
  auto placed_lower_result =
      node->GetOpDescBarePtr()->TryGetExtAttr(kLoweringResult, PlacedLoweringResult(nullptr, LowerResult()));
  for (const auto &out_shape : placed_lower_result.GetResult()->out_shapes) {
    const auto out_chain = InitOutputChainFromEquivalentDataEdges(out_shape, kernel_names_2_exe_nodes);
    if (out_chain != nullptr) {
      output_shapes.emplace_back(out_chain);
    }
  }
  return ge::SUCCESS;
}

ge::Status CannProfiler::InitInputShapeInfo(const ge::NodePtr &node, std::vector<Chain *> &input_shapes,
                                            std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes) {
  const auto input_num = node->GetInDataNodesAndAnchors().size();
  if (input_shapes.empty()) {
    input_shapes.resize(input_num, nullptr);
  }
  GE_ASSERT_TRUE(input_shapes.size() == input_num);
  for (size_t i = 0UL; i < input_num; ++i) {
    const auto &in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    if (in_anchor == nullptr) {
      continue;
    }
    const auto &out_anchor = in_anchor->GetPeerOutAnchor();
    if (out_anchor == nullptr) {
      continue;
    }
    const auto peer_node = out_anchor->GetOwnerNodeBarePtr();
    if (peer_node == nullptr) {
      continue;
    }
    const auto &out_idx = out_anchor->GetIdx();
    auto placed_lower_result =
        peer_node->GetOpDescBarePtr()->TryGetExtAttr(kLoweringResult, PlacedLoweringResult(nullptr, LowerResult()));
    if (static_cast<size_t>(out_idx) >= placed_lower_result.GetResult()->out_shapes.size()) {
      GELOGW("[Cann Profiling] out idx [%d] is over out_shapes size [%zu] in lower result.", out_idx,
             placed_lower_result.GetResult()->out_shapes.size());
      continue;
    }
    const auto &out_shape = placed_lower_result.GetResult()->out_shapes[out_idx];
    auto out_chain = InitOutputChainFromEquivalentDataEdges(out_shape, kernel_names_2_exe_nodes);
    if (out_chain != nullptr) {
      input_shapes[i] = out_chain;
    }
  }
  return ge::SUCCESS;
}

ge::Status CannProfiler::InitShapeInfo(const ge::ComputeGraphPtr &graph,
                                       std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes) {
  for (auto &node : graph->GetAllNodes()) {
    if ((node == nullptr) || IsTypeNetOutput(node->GetTypePtr())) {
      continue;
    }
    const uint64_t name_hash = MsprofGetHashId(node->GetNamePtr(), node->GetName().length());
    auto &output_shapes = name_hashes_to_output_shapes_[name_hash];
    auto &input_shapes = name_hashes_to_input_shapes_[name_hash];
    InitOutputShapeInfo(node, output_shapes, kernel_names_2_exe_nodes);
    InitInputShapeInfo(node, input_shapes, kernel_names_2_exe_nodes);
  }
  return ge::SUCCESS;
}

ge::Status CannProfiler::InitTaskAndTensorInfo(const ExecutionData &execution_data,
                                               const ge::ComputeGraphPtr &compute_graph) {
  task_infos_.resize(execution_data.base_ed.node_num, nullptr);
  ai_core_node_flags_.resize(execution_data.base_ed.node_num, 0U);
  for (size_t i = 0UL; i < execution_data.base_ed.node_num; ++i) {
    const auto node = execution_data.base_ed.nodes[i];
    auto kernel_context = reinterpret_cast<KernelContext *>(&node->context);
    GE_ASSERT_NOTNULL(kernel_context);
    const auto kernel_extend_info = static_cast<const KernelExtendInfo *>(kernel_context->GetKernelExtend());
    GE_ASSERT_NOTNULL(kernel_extend_info);
    if (IsLaunchNode(kernel_extend_info->GetKernelType())) {
      GE_ASSERT_TRUE(node->node_id < prof_extend_infos_.size());
      const auto compute_node_info = static_cast<const ComputeNodeInfo *>(kernel_context->GetComputeNodeExtend());
      if (compute_node_info == nullptr) {
        GELOGW("Kernel %s has no compute node info, skip task info and tensor info.",
               kernel_extend_info->GetKernelName());
        continue;
      }
      const auto name_hash = prof_extend_infos_[node->node_id].node_name_idx;
      const auto iter = name_hashes_to_task_infos_.find(name_hash);
      if (iter == name_hashes_to_task_infos_.cend()) {
        name_hashes_to_task_infos_[name_hash] = MsprofGeProfTaskData{};
        auto task_info = &name_hashes_to_task_infos_[name_hash];
        InitTaskInfo(compute_graph, reinterpret_cast<ExtendedKernelContext *>(kernel_context),
                     prof_extend_infos_[node->node_id], *task_info);
        std::vector<MsprofGeProfTensorDataWrapper> tensor_info_wrappers{};
        InitTensorInfo(compute_node_info, tensor_info_wrappers);
        name_hashes_to_tensor_infos_[name_hash] = std::move(tensor_info_wrappers);
      }
      auto task_info = &name_hashes_to_task_infos_[name_hash];
      GE_ASSERT_TRUE(node->node_id < task_infos_.size());
      task_infos_[node->node_id] = task_info;
      if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
        ai_core_node_flags_[node->node_id] = 1U;
      }
    }
  }
  std::unordered_map<std::string, ge::FastNode *> kernel_names_2_exe_nodes;
  GE_ASSERT_SUCCESS(InitShapeInfo(compute_graph, kernel_names_2_exe_nodes));
  return ge::SUCCESS;
}

ge::Status CannProfiler::InitForCannDevice(const ExecutionData *execution_data) {
  InitNameAndTypeWithHash(*execution_data);
  const auto compute_graph =
      extend_info_->exe_graph->TryGetExtAttr(kComputeGraph, std::make_shared<ge::ComputeGraph>(kInvalidGraphName));
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_TRUE(compute_graph->GetName() != kInvalidGraphName);
  GE_ASSERT_SUCCESS(InitTaskAndTensorInfo(*execution_data, compute_graph));
  InitShapes();
  return ge::SUCCESS;
}

void CannProfiler::InitForGraphInference() {
  GELOGI("[Cann Profiling] Init for graph inference.");
  is_single_op_ = IsSingleOpScene(extend_info_->root_graph);
  if (is_single_op_) {
    iteration_num_ = static_cast<uint64_t>(kInvalidIterNum);
    model_identity_ = kInvalidModelId;
  }
  GELOGD("[Cann Profiling] Is single op profiling %d", static_cast<int32_t>(is_single_op_));
}

void CannProfiler::InitForCannDevice() {
  if (is_device_prof_inited_ || !IsEnabled(ProfilingType::kDevice)) {
    return;
  }
  const auto execution_data = static_cast<const ExecutionData *>(
      extend_info_->executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  if (execution_data == nullptr) {
    GELOGW("[Cann Profiling] Execution data is empty, do not init profiler.");
    return;
  }
  // todo will be deleted
  if (model_identity_ == 0U) {
    model_identity_ = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(extend_info_->executor));
  }
  GELOGI("[Cann Profiling] Init for cann device profiling.");
  // todo can not deal with single op and graph at the same time till now, which will be deleted
  InitForGraphInference();
  InitForCannDevice(execution_data);
  is_device_prof_inited_ = true;
}

ge::Status CannProfiler::InitHostSchData(const ExecutionData &execution_data) {
  host_sch_infos_.resize(execution_data.base_ed.node_num, MsprofGeProfHostSchData{});
  for (size_t i = 0UL; i < execution_data.base_ed.node_num; ++i) {
    const auto node = execution_data.base_ed.nodes[i];
    auto kernel_context = reinterpret_cast<KernelContext *>(&node->context);
    const auto kernel_extend_info = static_cast<const KernelExtendInfo *>(kernel_context->GetKernelExtend());
    if (SubscriberUtils::IsNodeNeedProf(kernel_extend_info->GetKernelType())) {
      host_sch_infos_[i].event = prof_extend_infos_[node->node_id].kernel_type_idx;
      host_sch_infos_[i].element = prof_extend_infos_[node->node_id].node_type_idx;
      const auto op_name_hash = prof_extend_infos_[node->node_id].node_name_idx;
      GE_ASSERT_EOK(memcpy_s(host_sch_infos_[i].reserve, MSPROF_GE_HOST_SCH_DATA_RESERVE_BYTES, &op_name_hash,
                             sizeof(op_name_hash)));
    } else {
      host_sch_infos_[i].event = 0UL;
    }
  }
  return ge::SUCCESS;
}

void CannProfiler::InitForCannHost() {
  if (is_host_prof_inited_ || !IsEnabled(ProfilingType::kCannHost)) {
    return;
  }
  const auto execution_data = static_cast<const ExecutionData *>(
      extend_info_->executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  if (execution_data == nullptr) {
    GELOGW("[Cann Profiling] Execution data is empty, do not init profiler.");
    return;
  }
  GELOGI("[Cann Profiling] Init for cann host profiling.");
  InitNameAndTypeWithHash(*execution_data);
  (void)InitHostSchData(*execution_data);
  is_host_prof_inited_ = true;
}

void CannProfiler::InitStreamAndDeviceId() {
  const auto execution_data = static_cast<const ExecutionData *>(
      extend_info_->executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  const auto stream_idx = CalcArgIndex(execution_data->base_ed.input_num, ExecuteArgIndex::kStream);
  auto rt_streams =
      reinterpret_cast<Chain *>(execution_data->base_ed.input_values[stream_idx])->GetValue<ContinuousVector *>();
  stream_ = *(reinterpret_cast<rtStream_t *>(rt_streams->MutableData()) + 0U);
  (void)rtGetDevice(&device_id_);
}

void CannProfiler::Init() {
  InitStreamAndDeviceId();
  InitForCannDevice();
  InitForCannHost();
}

ge::Status CannProfiler::ReportData(const int32_t device_id, void *const data, const size_t data_size,
                                    const std::string &tag_name) {
  ReporterData reporter_data{};
  reporter_data.deviceId = device_id;
  reporter_data.data = ge::PtrToPtr<void, uint8_t>(data);
  reporter_data.dataLen = data_size;
  GE_ASSERT_EOK(strncpy_s(reporter_data.tag, sizeof(reporter_data.tag), tag_name.c_str(), tag_name.size()));
  const int32_t ret = MsprofReportData(static_cast<uint32_t>(MsprofReporterModuleId::MSPROF_MODULE_FRAMEWORK),
                                       static_cast<uint32_t>(MsprofReporterCallbackType::MSPROF_REPORTER_REPORT),
                                       static_cast<void *>(&reporter_data), sizeof(ReporterData));
  if (ret != MSPROF_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Profiling reporter report failed, ret 0x%X", ret);
    GELOGE(ge::INTERNAL_ERROR, "[Call][ProfilingReporter]Failed, ret 0x%X", ret);
    return ge::INTERNAL_ERROR;
  }
  return ge::SUCCESS;
}

ge::Status CannProfiler::ReportStepInfo(uint32_t tag_id) const {
  if (is_single_op_) {
    return ge::SUCCESS;
  }
  const mmTimespec tick_count = mmGetTickCount();
  const int64_t prof_time = (tick_count.tv_sec * 1000000000L) + tick_count.tv_nsec;
  MsprofGeProfStepData step_info{};
  step_info.modelId = model_identity_;
  step_info.timeStamp = static_cast<uint64_t>(prof_time);
  step_info.threadId = mmGetTid();
  step_info.curIterNum = iteration_num_;
  GE_ASSERT_RT_OK(rtProfilerTraceEx(iteration_num_, static_cast<uint64_t>(model_identity_), tag_id, stream_));
  GE_ASSERT_RT_OK(rtGetTaskIdAndStreamID(&step_info.taskId, &step_info.streamId));
  GELOGD(
      "Profiling Step Info TraceTask execute async success, index_id = %lu, model_id = %lu, tag_id = %u, task_id = %u, "
      "stream_id = %u",
      iteration_num_, static_cast<uint64_t>(model_identity_), tag_id, step_info.taskId, step_info.streamId);
  step_info.tag = static_cast<uint8_t>(tag_id);
  GE_ASSERT_SUCCESS(ReportData(device_id_, &step_info, sizeof(step_info), kStepTagName));
  return ge::SUCCESS;
}

ge::Status CannProfiler::RecordTaskAndTensorInfo(const Node *node) {
  const mmTimespec tick_count = mmGetTickCount();
  const int64_t prof_time = (tick_count.tv_sec * 1000000000L) + tick_count.tv_nsec;
  uint32_t task_id = 0U;
  uint32_t stream_id = 0U;
  GE_ASSERT_RT_OK(rtGetTaskIdAndStreamID(&task_id, &stream_id));
  GELOGI("[Cann profiling] Task id is %u, stream id is %u", task_id, stream_id);
  GE_ASSERT_SUCCESS(RecordTaskInfo(*node, prof_time, task_id, stream_id));
  GE_ASSERT_SUCCESS(RecordTensorInfo(*node, prof_time, task_id, stream_id));
  return ge::SUCCESS;
}

ge::Status CannProfiler::RecordTaskInfo(const Node &node, const int64_t prof_time, const uint32_t task_id,
                                        const uint32_t stream_id) {
  auto &task_info = task_infos_[node.node_id];
  task_info->timeStamp = static_cast<uint64_t>(prof_time);
  task_info->threadId = mmGetTid();
  task_info->modelId = model_identity_;
  task_info->curIterNum = iteration_num_;
  task_info->taskId = task_id;
  task_info->streamId = stream_id;
  if (ai_core_node_flags_[node.node_id] != 0) {
    // todo use magic number now, enum class InputCommon will be moved to header file and included by this file
    task_info->blockDims =
        static_cast<uint32_t>(*reinterpret_cast<const KernelContext *>(&node.context)->GetInputPointer<uint64_t>(2UL));
    task_info->taskType = static_cast<uint32_t>(MSPROF_GE_TASK_TYPE_AI_CORE);
  } else {
    task_info->taskType = static_cast<uint32_t>(MSPROF_GE_TASK_TYPE_AI_CPU);
  }
  return ReportData(device_id_, task_info, sizeof(MsprofGeProfTaskData), kTaskTagName);
}

ge::Status CannProfiler::RecordTensorInfo(const Node &node, const int64_t prof_time, const uint32_t task_id,
                                          const uint32_t stream_id) {
  const auto name_hash = prof_extend_infos_[node.node_id].node_name_idx;
  auto &tensor_info_wrappers = name_hashes_to_tensor_infos_[name_hash];
  for (auto &tensor_info_wrapper : tensor_info_wrappers) {
    tensor_info_wrapper.tensor_info.streamId = stream_id;
    tensor_info_wrapper.tensor_info.taskId = task_id;
    tensor_info_wrapper.tensor_info.curIterNum = iteration_num_;
    tensor_info_wrapper.tensor_info.modelId = model_identity_;
    GE_ASSERT_EOK(memcpy_s(tensor_info_wrapper.tensor_info.reserve, sizeof(tensor_info_wrapper.tensor_info.reserve),
                           &prof_time, sizeof(prof_time)));
    if (!tensor_info_wrapper.shapes.empty()) {
      tensor_info_wrapper.FillShapeInfo();
    }
    GE_ASSERT_SUCCESS(ReportData(device_id_, &tensor_info_wrapper.tensor_info, sizeof(tensor_info_wrapper.tensor_info),
                                 kTensorTagName));
  }
  return ge::SUCCESS;
}

void CannProfiler::RecordHostSchData(ExecutorEvent event, MsprofGeProfHostSchData &host_sch_data) const {
  if (event == kExecuteStart) {
    host_sch_data.threadId = mmGetTid();
  }
  const mmTimespec tick_count = mmGetTickCount();
  const auto prof_time = static_cast<uint64_t>((tick_count.tv_sec * 1000000000L) + tick_count.tv_nsec);
  if (event == kExecuteStart) {
    host_sch_data.startTime = prof_time;
  } else {
    host_sch_data.endTime = prof_time;
    GELOGI("[Cann Profiling] Report host profiling data.");
    (void)ReportData(device_id_, &host_sch_data, sizeof(host_sch_data), kDynShapeOpExecuteData);
  }
}

ge::Status CannProfiler::DoHostProf(const Node *node, ExecutorEvent event) {
  if (node == nullptr) {
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(node->node_id < host_sch_infos_.size());
  if (host_sch_infos_[node->node_id].event != 0UL) {
    if ((event == kExecuteEnd) || (event == kExecuteStart)) {
      RecordHostSchData(event, host_sch_infos_[node->node_id]);
    }
  }
  return ge::SUCCESS;
}

ge::Status CannProfiler::DoDeviceProf(const Node *node, ExecutorEvent event) {
  if (node == nullptr) {
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(node->node_id < task_infos_.size());
  if ((event == ExecutorEvent::kExecuteEnd) && (task_infos_[node->node_id] != nullptr)) {
    return RecordTaskAndTensorInfo(node);
  }
  return ge::SUCCESS;
}

void CannProfiler::SaveDavinciModelId(ExecutorEvent event) {
  if (event == kModelStart) {
    const auto execution_data = static_cast<const ExecutionData *>(
        extend_info_->executor->GetExeGraphExecutor(kInitExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      auto kernel_context = reinterpret_cast<KernelContext *>(&execution_data->base_ed.nodes[i]->context);
      const auto kernel_extend_info = static_cast<const KernelExtendInfo *>(kernel_context->GetKernelExtend());
      if (IsDavinciModelCreate(kernel_extend_info->GetKernelType())) {
        davinci_model_ids_.emplace_back(execution_data->base_ed.nodes[i]->node_id);
      }
    }
  }
}

void CannProfiler::UpdateModelId(const Node *node, ExecutorEvent event) {
  if (event != kExecuteEnd) {
    return;
  }
  if (std::find(davinci_model_ids_.cbegin(), davinci_model_ids_.cend(), node->node_id) != davinci_model_ids_.cend()) {
    const auto context = reinterpret_cast<const KernelContext *>(&node->context);
    if ((context == nullptr) || (context->GetOutputPointer<ge::DavinciModel>(0UL) == nullptr)) {
      return;
    }
    const auto davinci_model_id = context->GetOutputPointer<ge::DavinciModel>(0UL)->GetModelId();
    model_identity_ = davinci_model_id;
    GELOGI("[Cann Profiling] Model id is %u.", davinci_model_id);
  }
}

void CannProfiler::OnExecuteEvent(int32_t sub_exe_graph_type, CannProfiler *profiler, ExecutorEvent event,
                                  const void *node, KernelStatus result) {
  (void)result;
  if (profiler == nullptr) {
    return;
  }

  if (!profiler->IsEnabled(ProfilingType::kCannHost) && !profiler->IsEnabled(ProfilingType::kDevice)) {
    return;
  }

  if (sub_exe_graph_type == kInitExeGraph) {
    profiler->SaveDavinciModelId(event);
    profiler->UpdateModelId(static_cast<const Node *>(node), event);
    return;
  }
  if (event == kModelStart) {
    profiler->Init();
    (void)profiler->ReportStepInfo(kStartTag);
  }
  if (profiler->IsEnabled(ProfilingType::kDevice)) {
    (void)profiler->DoDeviceProf(static_cast<const Node *>(node), event);
  }

  if (profiler->IsEnabled(ProfilingType::kCannHost)) {
    (void)profiler->DoHostProf(static_cast<const Node *>(node), event);
  }

  if (event == kModelEnd) {
    (void)profiler->ReportStepInfo(kEndTag);
    profiler->IncreaseIterationNum();
  }
}
}  // namespace gert
