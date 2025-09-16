/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_compile_summary_impl.h"

#include <memory>
#include <set>
#include "attr_utils.h"
#include "common/checker.h"
#include "common/plugin/ge_make_unique_util.h"
#include "ge/ge_api_error_codes.h"
#include "ge/ge_api_types.h"
#include "ge_context.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "util/mem_utils.h"
#include "framework/common/types.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "graph/utils/type_utils.h"

namespace ge {
namespace {
constexpr uint32_t kDataIndex = 0U;
constexpr uint32_t kGetDynamicDimsCount = 1U;
using DeviceMapping = std::map<tp::DeviceIndex, std::vector<int32_t>>;
// 工具类挪到本cpp内实现，待llm相关接口可以下线后同步删除
std::vector<tp::DeviceIndex> GetDeviceIndices(const DeviceMapping &device_mapping) {
  std::vector<tp::DeviceIndex> ret;
  ret.reserve(device_mapping.size());
  for (const auto &device_index_and_logic_device_id : device_mapping) {
    GELOGI("device_index: %s, id_vec: %s.", device_index_and_logic_device_id.first.DebugString().c_str(),
           ToString(device_index_and_logic_device_id.second).c_str());
    ret.emplace_back(device_index_and_logic_device_id.first);
  }
  return ret;
}

void InitDeviceMesh(const std::vector<tp::DeviceIndex> &device_list,
                    std::map<tp::DeviceIndex, int32_t> &device_index_to_device_id) {
  std::set<tp::DeviceIndex> devices(device_list.cbegin(), device_list.cend());
  std::map<std::string, std::vector<int32_t>> device_indexes_per_engine;
  for (const auto &device_index : devices) {
    auto &device_indexes = device_indexes_per_engine[device_index.engine_type];
    const auto device_id = static_cast<int32_t>(device_indexes_per_engine[device_index.engine_type].size());
    device_indexes.emplace_back(device_id);
    device_index_to_device_id[device_index] = device_id;
    GELOGD("Mapping device index to device id, %s -> %d", device_index.DebugString().c_str(), device_id);
  }
}

Status AxisSlicesToTensorSlices(const std::vector<std::vector<tp::DimSlice>> &axis_slices,
    std::vector<std::vector<tp::DimSlice>> &tensor_slices) {
  if (axis_slices.empty()) { // scalar
    GELOGD("Is scalar");
    tensor_slices = std::vector<std::vector<tp::DimSlice>>(1U);
    return SUCCESS;
  }
  size_t num_axes = axis_slices.size();
  std::vector<size_t> strides(num_axes);
  size_t stride = 1U;
  for (size_t i = num_axes; i > 0U; --i) {
    const size_t axis = i - 1;
    strides[axis] = stride;
    const auto num_slices_this_axis = axis_slices[axis].size();
    GE_CHK_BOOL_RET_STATUS(num_slices_this_axis > 0,
                           PARAM_INVALID, "Invalid tensor slice info, slice of axis[%zu] is empty", axis);
    stride *= num_slices_this_axis;
  }

  size_t num_slices = stride;
  for (size_t i = 0U; i < num_slices; ++i) {
    size_t slice_index = i;
    std::vector<tp::DimSlice> tensor_slice;
    for (size_t k = 0U; k < num_axes; ++k) {
      auto dim_index = slice_index / strides[k];
      slice_index = slice_index % strides[k];
      tensor_slice.emplace_back(axis_slices[k][dim_index]);
    }
    tensor_slices.emplace_back(tensor_slice);
  }
  return SUCCESS;
}

std::string DeviceListToString(const std::set<tp::DeviceIndex> &devices) {
  std::vector<std::string> device_descs;
  std::transform(devices.cbegin(), devices.cend(), std::back_inserter(device_descs),
                 [](const tp::DeviceIndex &device_index) {
    return device_index.DebugString();
  });
  return ToString(device_descs);
}

Status ParseTensorDeployment(const std::string tensor_deployment_str, const std::set<tp::DeviceIndex> valid_device_indices,
     std::map<tp::DeviceIndex, std::vector<tp::DimSlice>> &tensor_shardings, bool &tensors_is_sharded) {
  tp::TensorDeployment tensor_deployment;
  GE_ASSERT_SUCCESS(tp::TensorParallelAttrs::FromJson(tensor_deployment_str, tensor_deployment),
                    "Failed to parse json for tensor deployment");
  const auto &axis_slices = tensor_deployment.shard_deployment.axis_slices;
  std::vector<std::vector<tp::DimSlice>> tensor_slices;
  GE_ASSERT_SUCCESS(AxisSlicesToTensorSlices(axis_slices, tensor_slices),
                    "Failed to invoke AxisSlicesToTensorSlices, tensor_deployment = %s", tensor_deployment_str.c_str());
  tensors_is_sharded = tensor_slices.size() > 1U;
  std::set<tp::DeviceIndex> deployed_device_indices;
  GE_CHK_BOOL_RET_STATUS(tensor_slices.size() == tensor_deployment.shard_deployment.device_indices_each_slice.size(),
                         PARAM_INVALID,
                         "umber of tensor slices(%zu) mismatches that of device_indices_each_slice (%zu), "
                         "tensor_deployment = %s",
                         tensor_slices.size(), tensor_deployment.shard_deployment.device_indices_each_slice.size(),
                         tensor_deployment_str.c_str());
  for (size_t i = 0U; i < tensor_slices.size(); ++i) {
    for (const auto &device_index : tensor_deployment.shard_deployment.device_indices_each_slice[i]) {
      deployed_device_indices.emplace(device_index);
      tensor_shardings[device_index] = tensor_slices[i];
    }
  }

  GE_CHK_BOOL_RET_STATUS(valid_device_indices == deployed_device_indices,
                         PARAM_INVALID,
                         "Tensor deployment mismatches node deployment, former = %s, latter = %s",
                         DeviceListToString(valid_device_indices).c_str(),
                         DeviceListToString(deployed_device_indices).c_str());
  const std::string deployed_device_indices_str = DeviceListToString(deployed_device_indices);
  GELOGI("Deployed tensor to devices after parse: %s", deployed_device_indices_str.c_str());
  return SUCCESS;
}
}

CompiledGraphSummary::~CompiledGraphSummary() = default;

bool CompiledGraphSummary::IsStatic() const {
  return data_->IsStatic();
}

Status CompiledGraphSummary::GetConstMemorySize(size_t &size) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get const memory size!");
    size = 0ULL;
    return FAILED;
  }
  size = data_->GetConstMemorySize();
  return SUCCESS;
}

Status CompiledGraphSummary::GetFeatureMemorySize(size_t &size) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get feature memory size!");
    size = 0ULL;
    return FAILED;
  }
  size = data_->GetFeatureMemorySize();
  return SUCCESS;
}

Status CompiledGraphSummary::GetFixedFeatureMemorySize(size_t &size) const {
  // 这个接口支持纯静态图以及静态子图场景
  size = data_->GetFixedFeatureMemorySize();
  return SUCCESS;
}

std::vector<FeatureMemoryPtr> CompiledGraphSummary::GetAllFeatureMemoryTypeSize() const {
  // 这个接口支持纯静态图以及静态子图场景
  return data_->GetAllFeatureMemoryTypeSize();
}

Status CompiledGraphSummary::GetRefreshableFeatureMemorySize(size_t &size) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get feature memory size!");
    size = 0ULL;
    return FAILED;
  }
  size = data_->GetRefreshableFeatureMemorySize();
  return SUCCESS;
}

Status CompiledGraphSummary::GetFeatureMemoryBaseRefreshable (bool &v) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get feature memory refreshable!");
    v = false;
    return FAILED;
  }
  v = data_->IsFeatureMemoryBaseRefreshable();
  return SUCCESS;
}

Status CompiledGraphSummary::GetStreamNum(size_t &num) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get stream number!");
    num = 0ULL;
    return FAILED;
  }
  num = data_->GetStreamNum();
  return SUCCESS;
}

Status CompiledGraphSummary::GetEventNum(size_t &num) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get event number!");
    num = 0ULL;
    return FAILED;
  }
  num = data_->GetEventNum();
  return SUCCESS;
}

Status CompiledGraphSummary::GetOutputShapes(std::vector<ge::Shape> &shapes) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get output shapes!");
    return FAILED;
  }
  shapes = data_->GetOutputShapes();
  return SUCCESS;
}

Status CompiledGraphSummary::GetOutputDtypes(std::vector<ge::DataType> &dtypes) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get output dtypes!");
    return FAILED;
  }
  dtypes = data_->GetOutputDtypes();
  return SUCCESS;
}

Status CompiledGraphSummary::GetIOIndexesWithSameAddr(std::vector<std::pair<uint32_t, uint32_t>> &io_indexes) const {
  if (!data_->IsStatic()) {
    GELOGW("Compiled graph is not static, can not get IO indexes with same address!");
    return FAILED;
  }
  io_indexes = data_->GetIOIndexesWithSameAddr();
  return SUCCESS;
}

Status CompiledGraphSummary::GetInputShardMethod(
    std::map<std::string, std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>>>
        &device_id_to_tensor_deployment) const {
  device_id_to_tensor_deployment = data_->GetDistributedRefDataDeployment();
  return SUCCESS;
}

CompiledGraphSummaryPtr CompiledGraphSummary::Builder::Build(const GeModelPtr &ge_model,
                                                             const GeRootModelPtr &ge_root_model) {
  CompiledGraphSummaryPtr summary(new (std::nothrow) CompiledGraphSummary());
  GE_ASSERT_NOTNULL(summary);

  summary->data_ = MakeShared<CompiledGraphSummary::SummaryData>();
  GE_ASSERT_NOTNULL(summary->data_);
  const auto &root_graph = ge_root_model->GetRootGraph();
  GE_ASSERT_NOTNULL(root_graph);
  bool is_dsp_partitioned_graph = false;
  (void)AttrUtils::GetBool(root_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dsp_partitioned_graph);
  GE_ASSERT_SUCCESS(summary->data_->SetDistributedRefDataTensorSize(ge_model));
  summary->data_->is_static_ = !(root_graph->GetGraphUnknownFlag() || is_dsp_partitioned_graph);
  // 支持动态图中静态子图获取对应的fix地址大小数据
  GE_ASSERT_SUCCESS(summary->data_->SetFixedFeatureMemorySize(ge_model, ge_root_model));
  if (!summary->data_->is_static_) {
    GELOGI("Dynamic graph summary build success, graph_name:%s, model_name:%s",
           root_graph->GetName().c_str(), ge_model->GetName().c_str());
    return summary;
  }
  GE_ASSERT_SUCCESS(summary->data_->SetConstMemorySize(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetFeatureMemorySize(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetRefreshablFeatureMemorySize(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetFeatureMemoryBaseRefreshable(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetStreamNum(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetEventNum(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetOutputTensorInfo(ge_model));
  GE_ASSERT_SUCCESS(summary->data_->SetIOIndexesWithSameAddr(ge_model));
  GELOGI("Static graph summary build success, graph_name:%s, model_name:%s",
         root_graph->GetName().c_str(), ge_model->GetName().c_str());
  return summary;
}

std::vector<FeatureMemoryPtr> CompiledGraphSummary::SummaryData::GetAllFeatureMemoryTypeSize() const {
  return feature_memory_;
}

Status CompiledGraphSummary::SummaryData::SetConstMemorySize(const GeModelPtr &ge_model) {
  size_t ori_const_mem_size = 0UL;
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, ori_const_mem_size));
  const_mem_size_ = (ori_const_mem_size == 0UL) ? 512UL : ori_const_mem_size;
  GELOGI("model_name:%s const_mem_size:%zu, ori_const_mem_size:%zu.", ge_model->GetName().c_str(), const_mem_size_,
         ori_const_mem_size);
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetFeatureMemorySize(const GeModelPtr &ge_model) {
  size_t feature_size_with_input_output = 0UL;
  size_t input_output_size = 0UL;
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, feature_size_with_input_output));
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, input_output_size));
  GE_ASSERT(feature_size_with_input_output >= input_output_size,
            "feature_size_with_input_output:%zu, input_output_size:%zu",
            feature_size_with_input_output, input_output_size);
  // 临时方案：feature_mem_size为0的情况下，app不会设置fm地址，davinci_model会申请“包含zero_copy_mem_size的fm内存”；对于执行态给
  // device内存的场景，GE不需要申请“包含zero_copy_mem_size的fm内存”，考虑修改davinci_model影响性大，采用以下临时方案：
  // const mem size 或 fm mem size为0时，给外部返回512
  const size_t ori_feature_mem_size = feature_size_with_input_output - input_output_size;
  feature_mem_size_ = (ori_feature_mem_size == 0UL) ? 512UL : ori_feature_mem_size;
  GELOGI("model_name:%s ori_feature_size:%zu, input_output_size:%zu, total_size:%zu, feature_size:%zu.",
         ge_model->GetName().c_str(), ori_feature_mem_size, input_output_size, feature_size_with_input_output,
         feature_mem_size_);
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetFixedFeatureMemorySize(const GeModelPtr &ge_model,
                                                                    const GeRootModelPtr &ge_root_model) {
  (void)ge_model;
  GE_ASSERT_SUCCESS(ge_root_model->GetSummaryFeatureMemory(feature_memory_, fixed_feature_mem_size_));
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetRefreshablFeatureMemorySize(const GeModelPtr &ge_model) {
  size_t feature_size_with_input_output = 0UL;
  size_t input_output_size = 0UL;
  size_t fixed_mem_size = 0UL;
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, feature_size_with_input_output));
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, input_output_size));
  std::vector<std::vector<int64_t>> sub_mem_infos;
  (void)AttrUtils::GetListListInt(ge_model, ATTR_MODEL_SUB_MEMORY_INFO, sub_mem_infos);
  for (size_t index = 0UL; index < sub_mem_infos.size(); ++index) {
    const auto &sub_memory_info = sub_mem_infos[index];
    // 0U: memory_type, 1U:logic_memory_base, 2U:memory_size, 3U:is_fixed_addr_prior
    bool is_fixed_addr_prior = (sub_memory_info.size() > 3U) ? (sub_memory_info[3U] != 0UL) : false;
    // 2U:memory_size, is_fixed_addr_prior is true set memory size to fixed size
    fixed_mem_size += (is_fixed_addr_prior ? sub_memory_info[2U] : 0UL);
  }
  GE_ASSERT(feature_size_with_input_output >= (input_output_size + fixed_mem_size),
            "feature_size_with_input_output:%zu, input_output_size:%zu, fixed_mem_size:%zu",
            feature_size_with_input_output, input_output_size, fixed_mem_size);
  // 临时方案：feature_mem_size为0的情况下，app不会设置fm地址，davinci_model会申请“包含zero_copy_mem_size的fm内存”；对于执行态给
  // device内存的场景，GE不需要申请“包含zero_copy_mem_size的fm内存”，考虑修改davinci_model影响性大，采用以下临时方案：
  // const mem size 或 fm mem size为0时，给外部返回512
  const size_t ori_feature_mem_size = feature_size_with_input_output - input_output_size - fixed_mem_size;
  refreshable_feature_mem_size_ = (ori_feature_mem_size == 0UL) ? 512UL : ori_feature_mem_size;
  GELOGI("model_name:%s ori_feature_size:%zu, input_output_size:%zu, fixed_mem_size:%zu,"
         " total_size:%zu, feature_size:%zu.",
         ge_model->GetName().c_str(), ori_feature_mem_size, input_output_size, fixed_mem_size,
         feature_size_with_input_output, refreshable_feature_mem_size_);
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetFeatureMemoryBaseRefreshable(const GeModelPtr &ge_model) {
  (void)ge_model;
  std::string is_refreshable;
  (void)GetContext().GetOption(OPTION_FEATURE_BASE_REFRESHABLE, is_refreshable);
  static const std::string kEnabled = "1";
  is_feature_mem_refreshable_ = (is_refreshable == kEnabled);
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetStreamNum(const GeModelPtr &ge_model) {
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_STREAM_NUM, stream_num_));
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetEventNum(const GeModelPtr &ge_model) {
  GE_ASSERT(AttrUtils::GetInt(ge_model, ATTR_MODEL_EVENT_NUM, event_num_));
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetOutputTensorInfo(const GeModelPtr &ge_model) {
  const auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  for (const auto &node : compute_graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() == NETOUTPUT) {
      const auto &tensor_descs = node->GetOpDesc()->GetAllInputsDescPtr();
      uint32_t id = 0U;
      bool is_no_tiling = false;
      (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ATTR_NAME_OP_NO_TILING, is_no_tiling);
      for (const auto &tensor_desc : tensor_descs) {
        GE_ASSERT_NOTNULL(tensor_desc);
        std::vector<int64_t> output_dims;
        if ((is_no_tiling) && (tensor_desc->GetShape().IsUnknownShape())) {
          // no tiling场景，此场景输出shape不受输入shape影响，虽然输入shape存在-1，但是依然可以下沉
          // 当前子图分档场景下，netoutput是notiling的，他的输入shape存在-1，需要适配成获取shaperange中的
          // max_shape给用户
          std::vector<std::pair<int64_t, int64_t>> shape_ranges;
          GE_ASSERT_SUCCESS(tensor_desc->GetShapeRange(shape_ranges));
          for (const auto &range : shape_ranges) {
            output_dims.emplace_back(range.second);
          }
          GE_ASSERT_TRUE(!output_dims.empty(),
              "No tiling node: %s shape is unknown, but has no shape range.", node->GetNamePtr());
        } else {
          output_dims = tensor_desc->GetShape().GetDims();
        }
        GELOGD("Node:%s input[%u] shape:%s datatype:%s", node->GetName().c_str(), id++,
                GeShape(output_dims).ToString().c_str(),
                TypeUtils::DataTypeToSerialString(tensor_desc->GetDataType()).c_str());
        netoutput_shapes_.emplace_back(Shape(output_dims));
        netoutput_dtypes_.emplace_back(tensor_desc->GetDataType());
      }
    }
  }
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::ConstructIoOffsetToRoleToIndex(const ComputeGraphPtr &compute_graph,
  std::map<int64_t, map<int32_t, std::vector<uint32_t>>> &io_offset_to_role_to_index) const {
  uint32_t graph_id = compute_graph->GetGraphID();
  uint32_t data_op_index = 0U;
  uint32_t input_index = 0U;
  uint32_t output_index = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    const auto op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (OpTypeUtils::IsDataNode(op_desc->GetType())) {
      input_index = data_op_index;
      if (AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, input_index)) {
        GELOGD("graph_id:%u, new input index:%u, old input index:%u", graph_id, input_index, data_op_index);
      }

      const auto &input_offset = op_desc->GetOutputOffset();
      if (input_offset.empty()) {
        GELOGW("graph_id:%u op index:%u input offset is empty", graph_id, input_index);
        data_op_index++;
        continue;
      }

      io_offset_to_role_to_index[input_offset[kDataIndex]][static_cast<int32_t>(ModelIORole::KInput)]
        .push_back(input_index);
      GELOGD("graph_id:%u node:%s input index:%d offset:%ld",
        graph_id, node->GetName().c_str(), input_index, input_offset[kDataIndex]);
      data_op_index++;
    } else if (node->GetType() == NETOUTPUT) {
      const auto &output_offsets = op_desc->GetInputOffset();
      if (output_offsets.empty()) {
        GELOGW("graph_id:%u netoutput[%s] input offset is empty", graph_id, node->GetName().c_str());
        continue;
      }

      size_t actual_output_size = output_offsets.size();
      bool getnext_sink_dynamic = false;
      if (AttrUtils::GetBool(op_desc, ATTR_GETNEXT_SINK_DYNMAIC, getnext_sink_dynamic) && getnext_sink_dynamic) {
        actual_output_size -= kGetDynamicDimsCount;
        GELOGI("graph_id:%u ATTR_GETNEXT_SINK_DYNMAIC has been set and is true, node: %s, output size:%zu",
          graph_id, op_desc->GetName().c_str(), actual_output_size);
      }

      for (size_t i = 0U; i < actual_output_size; i++) {
        io_offset_to_role_to_index[output_offsets[i]][static_cast<int32_t>(ModelIORole::KOutput)]
          .push_back(output_index);
        GELOGD("graph_id:%u node:%s output index:%d offset:%lld",
          graph_id, node->GetName().c_str(), output_index, output_offsets[i]);
        output_index++;
      }
    }
  }
  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetIOIndexesWithSameAddr(const GeModelPtr &ge_model) {
  const auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);

  std::map<int64_t, map<int32_t, std::vector<uint32_t>>> io_offset_to_role_to_index;
  GE_ASSERT_SUCCESS(ConstructIoOffsetToRoleToIndex(compute_graph, io_offset_to_role_to_index));

  uint32_t graph_id = compute_graph->GetGraphID();
  for (auto &it : io_offset_to_role_to_index) {
    const auto input_to_indexes = it.second.find(static_cast<int32_t>(ModelIORole::KInput));
    const auto output_to_indexes = it.second.find(static_cast<int32_t>(ModelIORole::KOutput));
    if ((input_to_indexes == it.second.end()) || (output_to_indexes == it.second.end())) {
        GELOGD("graph_id:%u offset %lld has no matching inputs and outputs with same addr", graph_id, it.first);
      continue;
    }

    if (input_to_indexes->second.size() != 1U) {
      GELOGW("graph_id:%u offset %lld input index list size %zu, more than one",
        graph_id, it.first, input_to_indexes->second.size());
      continue;
    }

    for (auto output_index : output_to_indexes->second) {
      io_indexes_with_same_addr_.emplace_back(std::make_pair(input_to_indexes->second[kDataIndex], output_index));
      GELOGI("graph_id:%u input index:%u output index:%u has the same offset:%lld",
        graph_id, input_to_indexes->second[kDataIndex], output_index, it.first);
    }
  }

  return SUCCESS;
}

Status CompiledGraphSummary::SummaryData::SetDistributedRefDataTensorSize(const GeModelPtr &ge_model) {
  const auto &compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  std::string shard_graph_ext_attrs_value;
  (void)AttrUtils::GetStr(compute_graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, shard_graph_ext_attrs_value);
  if (shard_graph_ext_attrs_value.empty()) {
    GELOGD("Attr %s has not been set", ATTR_NAME_SHARD_GRAPH_EXT_ATTRS.c_str());
    return SUCCESS;
  }
  GELOGD("Attr %s has been set, value is:%s", ATTR_NAME_SHARD_GRAPH_EXT_ATTRS.c_str(),
          shard_graph_ext_attrs_value.c_str());
  tp::ShardGraphExtAttrs shard_graph_ext_attrs;
  GE_ASSERT_SUCCESS(tp::TensorParallelAttrs::FromJson(shard_graph_ext_attrs_value, shard_graph_ext_attrs),
                    "Failed to parse shard_graph_ext_attrs_value");
  std::map<tp::DeviceIndex, int32_t> device_index_to_device_id;
  InitDeviceMesh(GetDeviceIndices(shard_graph_ext_attrs.dev_index_to_logic_dev_id), device_index_to_device_id);

  for (const auto &node : compute_graph->GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() != REFDATA) {
      continue;
    }
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (refdata_device_to_dim_slices_.find(op_desc->GetName()) != refdata_device_to_dim_slices_.cend()) {
      continue;
    }

    auto &device_to_dim_slices = refdata_device_to_dim_slices_[op_desc->GetName()];
    const auto &tensor_desc = op_desc->MutableInputDesc(0U);
    GE_CHECK_NOTNULL(tensor_desc);
    std::string tensor_deployment_value;
    (void)AttrUtils::GetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_value);
    std::string node_deployment_value;
    (void)AttrUtils::GetStr(op_desc, ATTR_NAME_NODE_DEPLOYMENT, node_deployment_value);
    GELOGD("the deployment of [%s, %s] is tensor_deployment:%s, node_deployment:%s", op_desc->GetName().c_str(),
           op_desc->GetType().c_str(), tensor_deployment_value.c_str(), node_deployment_value.c_str());

    if (node_deployment_value.empty() || tensor_deployment_value.empty()) {
      GELOGD("[%s] was not shared, as tensor_deployment:%s or node_deployment:%s is empty", op_desc->GetName().c_str(),
             tensor_deployment_value.c_str(), node_deployment_value.c_str());
      continue;
    }

    // Parse node deployment
    tp::NodeDeployment node_deployment;
    GE_ASSERT_SUCCESS(tp::TensorParallelAttrs::FromJson(node_deployment_value, node_deployment),
                      "[%s(%s)] Failed to parse node deployment", op_desc->GetName().c_str(),
                      op_desc->GetType().c_str());
    if (node_deployment.devices.empty()) {
      GELOGD("[%s] was not marked NodeDeployment attr", op_desc->GetName().c_str());
      continue;
    }

    std::set<tp::DeviceIndex> valid_device_indices;
    valid_device_indices.insert(node_deployment.devices.cbegin(), node_deployment.devices.cend());
    std::map<tp::DeviceIndex, std::vector<tp::DimSlice>> tensor_shardings;
    bool tensors_is_sharded;
    GE_CHK_STATUS_RET(ParseTensorDeployment(tensor_deployment_value, valid_device_indices, tensor_shardings,
        tensors_is_sharded), "[%s] failed to parse input tensor deployment", op_desc->GetName().c_str());
    for (const auto &iter : tensor_shardings) {
      auto device_id = -1;
      const decltype(device_index_to_device_id)::const_iterator it = device_index_to_device_id.find(iter.first);
      if (it != device_index_to_device_id.cend()) {
        device_id = it->second;
      }
      std::vector<std::pair<int64_t, int64_t>> dim_slices;
      for (const auto dim_slice : iter.second) {
        dim_slices.emplace_back(dim_slice.begin, dim_slice.end);
        GELOGD("RefData %s device id:%d, shard info:[%d,%d]", op_desc->GetName().c_str(), device_id,
                dim_slice.begin, dim_slice.end);
      }
      device_to_dim_slices.emplace(device_id, dim_slices);
    }
  }
  return SUCCESS;
}
}  // namespace ge
