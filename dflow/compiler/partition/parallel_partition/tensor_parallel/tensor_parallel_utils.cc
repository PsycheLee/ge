/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include <algorithm>
#include "common/ge_inner_error_codes.h"
#include "common/debug/log.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "common/checker.h"
#include "common/plugin/ge_util.h"
#include "common/string_util.h"
#include "external/graph/operator_factory.h"
#include "graph/anchor.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/passes/standard_optimize/prune_pass.h"
#include "dflow/compiler/partition/graph_deployment_optimizer_impl.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/file_utils.h"
#include "runtime/rt.h"
#include "exec_runtime/execution_runtime.h"
#include "framework/common/types.h"
#include "inc/kernel_factory.h"
#include "inc/kernel.h"
#include "graph/ge_context.h"
namespace ge {
namespace tp {
namespace {
using HcomGroups = std::map<std::string, std::vector<std::string>>;
using SerializedModelEvents = std::map<std::string, std::vector<std::string>>;
using DeviceMapping = std::map<DeviceIndex, std::vector<int32_t>>;
using ModelsEvents = std::map<std::string, std::map<std::string, std::vector<Endpoint>>>;
using SerializedModelsEvents = std::map<std::string, std::map<std::string, std::vector<std::string>>>;
constexpr const char_t *kHelperVersion = "Ascend310P3";
constexpr char const *kTmpWeight = "air_weight/";
constexpr char_t kMasterSlaveMode[] = "MasterSlave";
constexpr int64_t kBlockSize = 10485760;
template<typename T>
Status DoSetTensorValue(const std::vector<T> &value, const DataType data_type, GeTensor &ge_tensor) {
  const auto &tensor_data = PtrToPtr<T, uint8_t>(value.data());
  const auto &tensor_size = value.size() * sizeof(T);
  GE_CHK_GRAPH_STATUS_RET(ge_tensor.SetData(tensor_data, tensor_size),
                          "Failed to set tensor data, size = %zu",
                          tensor_size);
  GeShape shape(std::vector<int64_t>{static_cast<int64_t>(value.size())});
  auto &tensor_desc = ge_tensor.MutableTensorDesc();
  tensor_desc.SetShape(std::move(shape));
  tensor_desc.SetDataType(data_type);
  return SUCCESS;
}

template<typename T>
Status DoSetTensorValue(const T value, const DataType data_type, GeTensor &ge_tensor) {
  GE_CHK_GRAPH_STATUS_RET(ge_tensor.SetData(PtrToPtr<int32_t, uint8_t>(&value), sizeof(value)),
                          "Failed to set tensor data");
  auto &tensor_desc = ge_tensor.MutableTensorDesc();
  tensor_desc.SetDataType(data_type);
  tensor_desc.SetShape(GeShape(std::vector<int64_t>{}));
  return SUCCESS;
}

bool IsVariable(const NodePtr &node) {
  return (node != nullptr) && ((node->GetType() == VARIABLE) || (node->GetType() == VARIABLEV2));
}

SerializedModelsEvents ModelEventsToSerializedModelEvents(const ModelsEvents &graph_names_to_endpoints) {
  SerializedModelsEvents serialized_models_events;
  for (const auto &graph_name_and_endpoints : graph_names_to_endpoints) {
    const auto &graph_name = graph_name_and_endpoints.first;
    const auto &names_to_endpoints = graph_name_and_endpoints.second;
    SerializedModelEvents serialized_model_events;
    for (const auto &name_to_endpoints : names_to_endpoints) {
      const auto &endpoint_name = name_to_endpoints.first;
      for (const auto &item : name_to_endpoints.second) {
        const auto &serialize_string = item.SerializeToString();
        serialized_model_events[endpoint_name].emplace_back(serialize_string);
        GELOGD("Serialize endpoint:%s serialized string = %s", endpoint_name.c_str(), serialize_string.c_str());
      }
    }
    serialized_models_events[graph_name] = serialized_model_events;
  }
  return serialized_models_events;
}

Status SerializedModelEventsToModelEvents(const SerializedModelsEvents &serialized_models_events,
                                          ModelsEvents &models_events) {
  for (const auto &graph_name_and_endpoints : serialized_models_events) {
    std::map<std::string, std::vector<Endpoint>> endpoints_map;
    for (const auto &name_to_endpoints : graph_name_and_endpoints.second) {
      const auto &endpoint_name = name_to_endpoints.first;
      std::vector<Endpoint> endpoints;
      for (const auto &endpoint_proto_string : name_to_endpoints.second) {
        Endpoint end(endpoint_name, EndpointType::kQueue);
        GE_ASSERT_TRUE(end.ParseFromString(endpoint_proto_string),
                       "[Parse][FromString] failed, endpoint proto string = %s, name = %s",
                       endpoint_proto_string.c_str(), endpoint_name.c_str());
        endpoints.emplace_back(end);
        GELOGD("Parse endpoint:%s serialized string = %s", endpoint_name.c_str(), endpoint_proto_string.c_str());
      }
      endpoints_map[endpoint_name] = endpoints;
    }
    models_events[graph_name_and_endpoints.first] = endpoints_map;
  }
  return SUCCESS;
}

bool IsShardRootGraphNode(const NodePtr &node) {
  return (node != nullptr) && ((node->GetType() == PARTITIONEDCALL) || OpTypeUtils::IsDataNode(node->GetType()) ||
                               (node->GetType() == NETOUTPUT));
}

ComputeGraphPtr CreateGraphByDeviceIndex(const std::vector<int32_t> &logic_device_id, const std::string &name) {
  const std::string logic_device_id_str = StrJoin(logic_device_id.begin(), logic_device_id.end(), "_");
  auto graph = MakeShared<ComputeGraph>(name + "_" + logic_device_id_str + "_V0");
  GELOGD("root graph created, name = %s, logical device id = %s", graph->GetName().c_str(),
         ToString(logic_device_id).c_str());
  return graph;
}

bool NeedKeepByDeviceIndex(const NodePtr &node, const std::vector<int32_t> &logic_dev_id,
                           const DeviceMapping &device_mapping) {
  tp::DeviceIndex partitioned_call_dev_index;
  std::string json_string;
  (void)AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_DEVICE_INDEX, json_string);
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(json_string, partitioned_call_dev_index),
                    "[From][Json] failed, json string = %s", json_string.c_str());
  const DeviceMapping::const_iterator iter = device_mapping.find(partitioned_call_dev_index);
  GE_ASSERT_TRUE(iter != device_mapping.cend());
  if (logic_dev_id == iter->second) {
    GELOGI("Need keep this partitioned call node = %s, device index = %s", node->GetNamePtr(),
           ToString(logic_dev_id).c_str());
    return true;
  }
  return false;
}

Status RecordKeptNodesOnHeteRootGraph(const ComputeGraphPtr &root_graph, const std::vector<int32_t> &logic_dev_id,
                                      const DeviceMapping &device_mapping,
                                      std::set<std::string> &names_to_keep,
                                      std::vector<NodePtr> &partitioned_call_nodes) {
  for (const auto &root_node : root_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(root_node->GetType()) || (root_node->GetType() == NETOUTPUT)) {
      names_to_keep.insert(root_node->GetName());
      continue;
    }
    if ((root_node->GetType() == PARTITIONEDCALL) && NeedKeepByDeviceIndex(root_node, logic_dev_id, device_mapping)) {
      names_to_keep.insert(root_node->GetName());
      partitioned_call_nodes.emplace_back(root_node);
      GELOGD("Record kept node:%s on heterogeneous root graph.", root_node->GetNamePtr());
    }
  }
  return SUCCESS;
}

void UnlinkCroppedNode(const ComputeGraphPtr &root_graph, const std::set<std::string> &names_to_keep) {
  for (const auto &node : root_graph->GetDirectNode()) {
    const auto &node_name = node->GetName();
    if (names_to_keep.count(node_name) == 0U) {
      GELOGD("[%s] does not exist in current graph, remove it", node_name.c_str());
      NodeUtils::UnlinkAll(*node);
    }
  }
}

Status UpdateKeptSubgraphParent(const std::vector<NodePtr> &kept_partitioned_call_nodes,
                                const ComputeGraphPtr &hete_root_graph,
                                const ComputeGraphPtr &copy_root_graph) {
  for (const auto &node : kept_partitioned_call_nodes) {
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    GE_ASSERT_TRUE(subgraph_names.size() == 1UL, "Can not get subgraphs on node = %s", node->GetNamePtr());
    const auto subgraph_name = subgraph_names[0];
    // add direct subgraph to copy root graph
    const auto &tp_root_graph = hete_root_graph->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(tp_root_graph, "[Get][Subgraph] failed, name = %s", subgraph_name.c_str());
    // change subgraphs owner ship to copy root graph
    GE_ASSERT_SUCCESS(TensorParallelUtils::ChangeSubgraphsOwnerShip(tp_root_graph, copy_root_graph, tp_root_graph),
                      "[Change][Subgraph] subgraphs in graph[%s] from %s into %s failed.",
                      tp_root_graph->GetName().c_str(), tp_root_graph->GetName().c_str(),
                      copy_root_graph->GetName().c_str());
    auto copy_node = copy_root_graph->FindNode(node->GetName());
    GE_ASSERT_NOTNULL(copy_node, "[Find][Node] node = %s failed.", node->GetNamePtr());
    tp_root_graph->SetParentGraph(copy_root_graph);
    tp_root_graph->SetParentNode(copy_node);
    copy_root_graph->AddSubgraph(tp_root_graph);
  }
  return SUCCESS;
}

Status CollectDeployedDevices(const DeviceMapping &device_mapping,
                              const ComputeGraphPtr &root_graph,
                              std::set<std::vector<int32_t>> &collected_deployed_devices) {
  for (const auto &root_node : root_graph->GetDirectNode()) {
    GE_ASSERT_TRUE(IsShardRootGraphNode(root_node));
    if (root_node->GetType() != PARTITIONEDCALL) {
      continue;
    }
    GE_ASSERT_TRUE(!root_node->GetOpDesc()->GetSubgraphInstanceNames().empty());
    const auto &subgraph_name = root_node->GetOpDesc()->GetSubgraphInstanceName(0);
    const auto &subgraph = root_graph->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(subgraph, "Get subgraph = %s failed.", subgraph_name.c_str());
    std::string device_index_string;
    GE_ASSERT_TRUE(AttrUtils::GetStr(subgraph, ATTR_NAME_DEVICE_INDEX, device_index_string),
                   "[Get][Attr] failed, attr = %s, subgraph = %s", ATTR_NAME_DEVICE_INDEX.c_str(),
                   subgraph_name.c_str());
    tp::DeviceIndex device_index;
    GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(device_index_string, device_index),
                      "[From][Json] failed, device index json = %s", device_index_string.c_str());
    const DeviceMapping::const_iterator iter = device_mapping.find(device_index);
    GE_ASSERT_TRUE(iter != device_mapping.cend(), "Get logic device failed, device_index = %s, subgraph = %s",
                   device_index.DebugString().c_str(), subgraph_name.c_str());
    collected_deployed_devices.insert(iter->second);
  }
  return SUCCESS;
}

Status FillEmptyGraphInCopyRootGraph(const ComputeGraphPtr &hete_root_graph, const ComputeGraphPtr &copy_root_graph,
                                     std::vector<ComputeGraphPtr> &tmp_subgraphs) {
  for (const auto &copy_node : copy_root_graph->GetDirectNode()) {
    const auto &hete_root_node = hete_root_graph->FindNode(copy_node->GetName());
    GE_ASSERT_NOTNULL(hete_root_node, "[Find][Node] %s on graph %s failed.", copy_node->GetName().c_str(),
                      hete_root_graph->GetName().c_str());
    const auto &subgraph_names = hete_root_node->GetOpDesc()->GetSubgraphInstanceNames();
    uint32_t index = 0UL;
    for (const auto &subgraph_name : subgraph_names) {
      auto tmp_subgraph = MakeShared<ComputeGraph>(subgraph_name);
      GE_ASSERT_NOTNULL(tmp_subgraph);
      tmp_subgraph->SetParentGraph(copy_root_graph);
      tmp_subgraph->SetParentNode(copy_node);
      GE_ASSERT_GRAPH_SUCCESS(copy_root_graph->AddSubgraph(subgraph_name, tmp_subgraph));
      GE_ASSERT_GRAPH_SUCCESS(copy_node->GetOpDesc()->SetSubgraphInstanceName(index, subgraph_name),
                              "[Call][SetSubgraphInstanceName] for op:%s failed, index:%u, name:%s.",
                              copy_node->GetName().c_str(), index, subgraph_name.c_str());
      tmp_subgraphs.emplace_back(tmp_subgraph);
      index++;
    }
  }
  return SUCCESS;
}
}  // namespace
std::vector<int64_t> TensorParallelUtils::GetTensorShardShape(const std::vector<DimSlice> &dim_slices) {
  std::vector<int64_t> dims;
  std::transform(dim_slices.begin(), dim_slices.end(), std::back_inserter(dims), [](const DimSlice &dim_slice) {
    bool has_unknown_dim = (dim_slice.begin == -1) || (dim_slice.end == -1);
    int64_t range = has_unknown_dim ? static_cast<int64_t>(-1) : (dim_slice.end - dim_slice.begin);
    return range;
  });
  return dims;
}

Status TensorParallelUtils::ComputeTensorSlice(const ConstGeTensorPtr &tensor,
                                               const std::vector<DimSlice> &tensor_slice, GeTensorPtr &output_tensor) {
  auto slice_d_operator = ge::OperatorFactory::CreateOperator(SLICED, SLICED);
  GE_CHK_BOOL_RET_STATUS(!slice_d_operator.IsEmpty(), FAILED, "get op from OperatorFactory fail. opType: %s", SLICED);
  const auto slice_d_op = OpDescUtils::GetOpDescFromOperator(slice_d_operator);
  GE_CHECK_NOTNULL(slice_d_op);
  GE_CHK_GRAPH_STATUS_RET(slice_d_op->UpdateInputDesc(0U, tensor->GetTensorDesc()),
                          "Failed to update input desc for SliceD");
  std::vector<int64_t> offsets;
  std::vector<int64_t> sizes;
  for (const auto dim_slice : tensor_slice) {
    offsets.emplace_back(dim_slice.begin);
    sizes.emplace_back(dim_slice.end - dim_slice.begin);
  }
  (void)AttrUtils::SetListInt(slice_d_op, "offsets", offsets);
  (void)AttrUtils::SetListInt(slice_d_op, "size", sizes);

  auto slice_d_kernel = KernelFactory::Instance().Create(SLICED);
  GE_CHECK_NOTNULL(slice_d_kernel);
  std::vector<GeTensorPtr> outputs;
  GE_CHK_STATUS_RET(slice_d_kernel->Compute(slice_d_op, {tensor}, outputs), "Failed to invoke kernel of SliceD");
  output_tensor = std::move(outputs[0U]);
  return SUCCESS;
}

Status TensorParallelUtils::AxisSlicesToTensorSlices(
    const std::vector<std::vector<DimSlice>> &axis_slices,
    std::vector<std::vector<DimSlice>> &tensor_slices) {
  if (axis_slices.empty()) { // scalar
    GELOGD("Is scalar");
    tensor_slices = std::vector<std::vector<DimSlice>>(1U);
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
    std::vector<DimSlice> tensor_slice;
    for (size_t k = 0U; k < num_axes; ++k) {
      auto dim_index = slice_index / strides[k];
      slice_index = slice_index % strides[k];
      tensor_slice.emplace_back(axis_slices[k][dim_index]);
    }
    tensor_slices.emplace_back(tensor_slice);
  }
  return SUCCESS;
}

int32_t TensorParallelUtils::FindCommGroup(const std::vector<CommGroup> &comm_groups, const DeviceIndex &device_index) {
  int32_t group_index = 0;
  for (const auto &comm_group : comm_groups) {
    const auto &device_indices = comm_group.device_indices;
    if (std::find(device_indices.cbegin(), device_indices.cend(), device_index) != device_indices.cend()) {
      return group_index;
    }
    ++group_index;
  }
  return -1;
}

Status TensorParallelUtils::GetDeviceIndex(const NodePtr &node, DeviceIndex &device_index) {
  GE_ASSERT_NOTNULL(node);
  std::string device_index_str;
  GE_ASSERT_TRUE(AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_DEVICE_INDEX, device_index_str),
                 "[%s] Failed to get attr device_index", node->GetName().c_str());
  return TensorParallelAttrs::FromJson(device_index_str, device_index);
}

Status TensorParallelUtils::GetReshardAttr(const ConstNodePtr &node, unique_ptr<ReshardAttr> &reshard_attr) {
  const auto &op_desc = node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  std::string reshard_json_str;
  if (!AttrUtils::GetStr(op_desc, ATTR_NAME_TP_RESHARD_ATTR, reshard_json_str) || reshard_json_str.empty()) {
    return SUCCESS;
  }
  reshard_attr = MakeUnique<ReshardAttr>();
  GE_CHECK_NOTNULL(reshard_attr);
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(reshard_json_str, *reshard_attr),
                    "Failed to parse json for ReshardAttr, node = %s", node->GetName().c_str());
  return SUCCESS;
}

Status TensorParallelUtils::GetDeviceDeployment(const OpDesc &op_desc, NodeDeployment &node_deployment) {
  std::string node_deployment_str;
  if (!AttrUtils::GetStr(op_desc, ATTR_NAME_NODE_DEPLOYMENT, node_deployment_str)) {
    GELOGD("[%s(%s)] does not have node deployment attr", op_desc.GetName().c_str(), op_desc.GetType().c_str());
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(node_deployment_str, node_deployment),
                    "[%s(%s)] Failed to parse node deployment", op_desc.GetName().c_str(), op_desc.GetType().c_str());
  return SUCCESS;
}

std::string TensorParallelUtils::ShortKey(const DeviceIndex &device_index) {
  std::stringstream ss;
  ss << device_index.engine_type;
  for (const auto index : device_index.indices) {
    ss << '_' << index;
  }
  return ss.str();
}

std::string TensorParallelUtils::DeviceListToString(const std::vector<DeviceIndex> &device_list) {
  std::vector<std::string> device_descs;
  std::transform(device_list.cbegin(), device_list.cend(), std::back_inserter(device_descs),
                 [](const DeviceIndex &device_index) {
                   return device_index.DebugString();
                 });
  return ToString(device_descs);
}

std::string TensorParallelUtils::DeviceListToString(const std::set<DeviceIndex> &devices) {
  std::vector<std::string> device_descs;
  std::transform(devices.cbegin(), devices.cend(), std::back_inserter(device_descs),
                 [](const DeviceIndex &device_index) {
    return device_index.DebugString();
  });
  return ToString(device_descs);
}

Status TensorParallelUtils::SetTensorValue(const std::vector<int64_t> &value, GeTensor &ge_tensor) {
  return DoSetTensorValue(value, DT_INT64, ge_tensor);
}

Status TensorParallelUtils::SetTensorValue(const std::vector<int32_t> &value, GeTensor &ge_tensor) {
  return DoSetTensorValue(value, DT_INT32, ge_tensor);
}

Status TensorParallelUtils::SetTensorValue(const int32_t value, GeTensor &ge_tensor) {
  return DoSetTensorValue(value, DT_INT32, ge_tensor);
}

Status TensorParallelUtils::InferShape(const NodePtr &node) {
  Operator op = OpDescUtils::CreateOperatorFromNode(node);
  GE_CHK_GRAPH_STATUS_RET(op.InferShapeAndType(), "[%s] Failed to infershape", node->GetName().c_str());
  int32_t output_index = 0;
  for (const auto &output_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
    GE_CHECK_NOTNULL(output_desc);
    GELOGD("[%s] after_infer, output[%d] shape = [%s]",
           node->GetName().c_str(), output_index, output_desc->GetShape().ToString().c_str());
    ++output_index;
  }
  return SUCCESS;
}

Status TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(const NodePtr &src_node,
                                                           int32_t output_index,
                                                           const NodePtr &dst_node,
                                                           int32_t input_index) {
  const auto &src_anchor = src_node->GetOutDataAnchor(output_index);
  GE_CHECK_NOTNULL(src_anchor);
  const auto &dst_anchor = dst_node->GetInDataAnchor(input_index);
  GE_CHECK_NOTNULL(dst_anchor);
  GE_CHK_GRAPH_STATUS_RET(src_anchor->LinkTo(dst_anchor),
                          "Failed to link anchors [%s:%d]->[%s:%d]",
                          src_node->GetName().c_str(), output_index,
                          dst_node->GetName().c_str(), input_index);
  GELOGD("Edge added: [%s:%d]->[%s:%d]",
         src_node->GetName().c_str(), output_index,
         dst_node->GetName().c_str(), input_index);
  const auto &tensor_desc = src_node->GetOpDesc()->GetOutputDesc(output_index);
  GE_CHK_GRAPH_STATUS_RET(dst_node->GetOpDesc()->UpdateInputDesc(input_index, tensor_desc),
                          "Failed to update input tensor desc, node = %s, index = %d",
                          dst_node->GetName().c_str(), input_index);
  return SUCCESS;
}

Status TensorParallelUtils::AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node) {
  const auto &src_anchor = src_node->GetOutControlAnchor();
  GE_CHECK_NOTNULL(src_anchor);
  const auto &dst_anchor = dst_node->GetInControlAnchor();
  if (!src_anchor->IsLinkedWith(dst_anchor)) {
    GE_CHK_GRAPH_STATUS_RET(src_anchor->LinkTo(dst_anchor),
                            "Failed to add control edge %s->%s",
                            src_node->GetName().c_str(),
                            dst_node->GetName().c_str());
  }
  return SUCCESS;
}

TensorParallelUtils::NodeUniqueInserter::NodeUniqueInserter(vector<NodePtr> &nodes) : nodes_(nodes) {}

bool TensorParallelUtils::IsConnectedViaQueue() {
  int32_t heterogeneous_flag = 0;
  std::string soc_version;
  (void)GetContext().GetOption(SOC_VERSION, soc_version);
  std::string distribute_flag;
  (void)GetContext().GetOption(DISTRIBUTED_CLUSTER_BUILD, distribute_flag);
  // current is online for heterogenous or offline to build heterogenous model without SPMD
  if ((rtGetIsHeterogenous(&heterogeneous_flag) == RT_ERROR_NONE &&
      (heterogeneous_flag == ge::ExecutionRuntime::kRuntimeTypeHeterogeneous)) ||
      (distribute_flag == "1" && soc_version == kHelperVersion)) {
    GELOGI("Get heterogeneous flag success, heterogeneous_flag = %d soc_version = %s",
           heterogeneous_flag, soc_version.c_str());
    return true;
  }
  return false;
}

OpDesc::Vistor<GeTensorDescPtr> TensorParallelUtils::GetAllInputsDescPtr(const ConstOpDescPtr &op_desc) {
  // for optimizer offload, contain the input that from the option input
  std::vector<GeTensorDescPtr> all_inputs_tensor_desc{};
  for (uint32_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
    const auto &tensor_desc = op_desc->MutableInputDesc(i);
    all_inputs_tensor_desc.push_back(tensor_desc);
  }
  return OpDesc::Vistor<GeTensorDescPtr>(op_desc, all_inputs_tensor_desc);
}

bool TensorParallelUtils::IsVarsNodeDeployCompleted(const ComputeGraphPtr &root_graph) {
  for (const auto &node : root_graph->GetAllNodes()) {
    if (!IsVariable(node)) {
      continue;
    }
    if (!AttrUtils::HasAttr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT)) {
      GELOGI("Node = %s do not has node deployment attr", node->GetNamePtr());
      return false;
    }
  }
  return true;
}

std::vector<DeviceIndex> TensorParallelUtils::GetDeviceIndices(const DeviceMapping &device_mapping) {
  std::vector<DeviceIndex> ret;
  ret.reserve(device_mapping.size());
  for (const auto &device_index_and_logic_device_id : device_mapping) {
    GELOGI("device_index: %s, id_vec: %s.", device_index_and_logic_device_id.first.DebugString().c_str(),
           ToString(device_index_and_logic_device_id.second).c_str());
    ret.emplace_back(device_index_and_logic_device_id.first);
  }
  return ret;
}

std::vector<std::vector<DeviceIndex>> TensorParallelUtils::PrepareDeviceIndices(const DeviceMapping &device_mapping) {
  std::map<std::vector<int32_t>, std::vector<DeviceIndex>> device_id_to_device_indexes;
  for (const auto &device_index_and_device_id : device_mapping) {
    device_id_to_device_indexes[device_index_and_device_id.second].emplace_back(device_index_and_device_id.first);
  }
  std::vector<std::vector<DeviceIndex>> ret;
  ret.reserve(device_id_to_device_indexes.size());
  for (const auto &device_id_and_device_index : device_id_to_device_indexes) {
    ret.emplace_back(device_id_and_device_index.second);
  }
  GELOGI("Success to prepare device indices, size:%zu", ret.size());
  return ret;
}

Status TensorParallelUtils::ParseTensorDeployment(const std::string tensor_deployment_str,
                                                   const std::set<DeviceIndex> valid_device_indices,
                                                   std::map<DeviceIndex, std::vector<DimSlice>> &tensor_shardings,
                                                   bool &tensors_is_sharded) {
  TensorDeployment tensor_deployment;
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(tensor_deployment_str, tensor_deployment),
                    "Failed to parse json for tensor deployment");
  const auto &axis_slices = tensor_deployment.shard_deployment.axis_slices;
  std::vector<std::vector<DimSlice>> tensor_slices;
  GE_ASSERT_SUCCESS(TensorParallelUtils::AxisSlicesToTensorSlices(axis_slices, tensor_slices),
                    "Failed to invoke AxisSlicesToTensorSlices, tensor_deployment = %s", tensor_deployment_str.c_str());
  tensors_is_sharded = tensor_slices.size() > 1U;
  std::set<DeviceIndex> deployed_device_indices;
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
                         TensorParallelUtils::DeviceListToString(valid_device_indices).c_str(),
                         TensorParallelUtils::DeviceListToString(deployed_device_indices).c_str());
  return SUCCESS;
}

Status TensorParallelUtils::SerializeExtAttrsToOneGraph(const ComputeGraphPtr &graph) {
  // construct graph ext attrs
  ShardGraphExtAttrs shard_graph_ext_attrs;
  const auto *device_mapping = graph->GetExtAttr<DeviceMapping>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  if (device_mapping != nullptr) {
    shard_graph_ext_attrs.dev_index_to_logic_dev_id = *device_mapping;
  }
  const auto *group_name_to_dev_ids = graph->GetExtAttr<HcomGroups>(ATTR_NAME_HCOM_GROUPS);
  if (group_name_to_dev_ids != nullptr) {
    shard_graph_ext_attrs.group_name_to_dev_ids = *group_name_to_dev_ids;
  }
  const auto *graph_names_to_endpoints = graph->GetExtAttr<ModelsEvents>(ATTR_NAME_MODEL_EVENTS);
  if (graph_names_to_endpoints != nullptr) {
    shard_graph_ext_attrs.graph_name_to_endpoints = ModelEventsToSerializedModelEvents(*graph_names_to_endpoints);
  }
  const auto &json_string = TensorParallelAttrs::ToJson(shard_graph_ext_attrs);
  GE_ASSERT_TRUE(AttrUtils::SetStr(graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, json_string),
                 "[Set][Str] to graph = %s, json = %s", graph->GetName().c_str(), json_string.c_str());
  return SUCCESS;
}

Status TensorParallelUtils::DeserializeExtAttrsFromOneGraph(const ComputeGraphPtr &graph) {
  std::string json_string;
  (void)AttrUtils::GetStr(graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, json_string);
  if (json_string.empty()) {
    return SUCCESS;
  }
  ShardGraphExtAttrs shard_graph_ext_attrs;
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(json_string, shard_graph_ext_attrs),
                    "[From][Json] failed, graph = %s, json_string = %s", graph->GetName().c_str(), json_string.c_str());
  if (!shard_graph_ext_attrs.dev_index_to_logic_dev_id.empty()) {
    GE_ASSERT_TRUE(
        graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, shard_graph_ext_attrs.dev_index_to_logic_dev_id),
        "[Set][ExtAttr] attr %s for graph = %s failed.", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str(),
        graph->GetName().c_str());
  }
  if (!shard_graph_ext_attrs.group_name_to_dev_ids.empty()) {
    GE_ASSERT_TRUE(
        graph->SetExtAttr(ATTR_NAME_HCOM_GROUPS, shard_graph_ext_attrs.group_name_to_dev_ids),
        "[Set][ExtAttr] attr %s for graph = %s failed.", ATTR_NAME_HCOM_GROUPS.c_str(),
        graph->GetName().c_str());
  }
  if (!shard_graph_ext_attrs.graph_name_to_endpoints.empty()) {
    ModelsEvents graph_name_to_endpoints;
    GE_ASSERT_SUCCESS(
        SerializedModelEventsToModelEvents(shard_graph_ext_attrs.graph_name_to_endpoints, graph_name_to_endpoints),
        "[SerializedModelsEvents][ToModelsEvents] failed, graph = %s, json_string = %s", graph->GetName().c_str(),
        json_string.c_str());
    GE_ASSERT_TRUE(graph->SetExtAttr(ATTR_NAME_MODEL_EVENTS, graph_name_to_endpoints),
        "[Set][ExtAttr] attr %s for graph = %s failed.", ATTR_NAME_MODEL_EVENTS.c_str(),
        graph->GetName().c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::SerializeExtAttrsToShardGraph(const ComputeGraphPtr &root_graph) {
  std::vector<ComputeGraphPtr> graphs{root_graph};
  const auto &subgraphs = root_graph->GetAllSubgraphs();
  graphs.insert(graphs.cend(), subgraphs.cbegin(), subgraphs.cend());
  for (const auto &graph : graphs) {
    GE_ASSERT_SUCCESS(SerializeExtAttrsToOneGraph(graph),
                     "[Serialize][ExtAttrs] to graph = %s failed, root_graph = %s.", graph->GetName().c_str(),
                      root_graph->GetName().c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::DeserializeExtAttrsFromShardGraph(const ComputeGraphPtr &root_graph) {
  std::vector<ComputeGraphPtr> graphs{root_graph};
  const auto &subgraphs = root_graph->GetAllSubgraphs();
  graphs.insert(graphs.cend(), subgraphs.cbegin(), subgraphs.cend());
  for (const auto &graph : graphs) {
    GE_ASSERT_SUCCESS(DeserializeExtAttrsFromOneGraph(graph),
                      "[Deserialize][ExtAttrs] from graph = %s failed, root_graph = %s.", graph->GetName().c_str(),
                      root_graph->GetName().c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::ChangeSubgraphsOwnerShip(const ComputeGraphPtr &old_root_graph,
                                                     const ComputeGraphPtr &new_root_graph,
                                                     const ComputeGraphPtr &partition_graph) {
  for (const auto &node : partition_graph->GetAllNodes()) {
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    for (const auto &subgraph_name : subgraph_names) {
      const auto &subgraph = old_root_graph->GetSubgraph(subgraph_name);
      GE_CHK_BOOL_RET_STATUS(subgraph != nullptr, FAILED,
                             "[Check][Subgraph] from %s failed, subgraph name[%s], node[%s]",
                             old_root_graph->GetName().c_str(), subgraph_name.c_str(), node->GetNamePtr());
      if (subgraph == new_root_graph) {
        GELOGD("Subgraph %s is equal to new_root_graph:%s, no need change.", subgraph_name.c_str(),
               new_root_graph->GetName().c_str());
        continue;
      }
      const auto &parent_graph = subgraph->GetParentGraph();
      if (parent_graph != nullptr) {
        subgraph->SetParentGraph(node->GetOwnerComputeGraph());
        subgraph->SetParentNode(node);
      }
      GELOGD("Change subgraph %s owner ship to partition graph %s.", subgraph_name.c_str(),
             new_root_graph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(old_root_graph->RemoveSubGraph(subgraph),
                              "[Remove][Subgraph] %s from root graph:%s failed.", subgraph_name.c_str(),
                              old_root_graph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(new_root_graph->AddSubgraph(subgraph_name, subgraph),
                              "[Add][Subgraph] %s to graph:%s failed.", subgraph_name.c_str(),
                              new_root_graph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::CollectNodesLinkWithNetOutput(const ComputeGraphPtr &root_graph,
                                                          const OpDescPtr &netoutput_op,
                                                          std::vector<NodePtr> &partitioned_call_nodes_link_data,
                                                          std::vector<NodePtr> &partitioned_call_nodes_link_control) {
  for (const auto &node : root_graph->GetDirectNode()) {
    if ((node->GetType() != PARTITIONEDCALL) || node->GetOpDesc()->GetSubgraphInstanceNames().empty()) {
      continue;
    }
    const auto &subgraph_name = node->GetOpDesc()->GetSubgraphInstanceName(0);
    const auto &subgraph = root_graph->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(subgraph, "[Get][Subgraph] %s failed of root graph:%s", subgraph_name.c_str(),
                      root_graph->GetName().c_str());
    const auto &netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
    if (netoutput == nullptr) {
      GELOGW("Subgraph:%s do not has netoutput, maybe it is invalid graph.", subgraph_name.c_str());
      continue;
    }
    DeviceIndex graph_device_index;
    GE_ASSERT_SUCCESS(TensorParallelUtils::GetDeviceIndex(node, graph_device_index));
    if (graph_device_index.engine_type == PNE_ID_CPU) {
      GELOGW("Do not support link data on host cpu(offload data/netoutput is not standardized)");
      partitioned_call_nodes_link_control.emplace_back(node);
      continue;
    }
    const auto &netoutput_input_tensors = netoutput->GetOpDesc()->GetAllInputsDescPtr();
    for (const auto &tensor_desc : netoutput_input_tensors) {
      netoutput_op->AddInputDesc(*tensor_desc);
      netoutput_op->AddOutputDesc(*tensor_desc);
    }
    if (!netoutput_input_tensors.empty()) {
      partitioned_call_nodes_link_data.emplace_back(node);
    } else {
      partitioned_call_nodes_link_control.emplace_back(node);
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::CreateNetOutputOnHeterogeneousRootGraph(const ComputeGraphPtr &root_graph) {
  GELOGD("Begin to add NetOutput link to all graphs of graph:%s", root_graph->GetName().c_str());
  auto netoutput_op = MakeShared<OpDesc>(NODE_NAME_NET_OUTPUT, NETOUTPUT);
  GE_CHECK_NOTNULL(netoutput_op);
  std::vector<NodePtr> partitioned_call_nodes_link_data;
  std::vector<NodePtr> partitioned_call_nodes_link_control;
  GE_ASSERT_SUCCESS(CollectNodesLinkWithNetOutput(root_graph, netoutput_op, partitioned_call_nodes_link_data,
                                                  partitioned_call_nodes_link_control));
  GE_ASSERT_TRUE((!partitioned_call_nodes_link_data.empty()) || (!partitioned_call_nodes_link_control.empty()),
                 "Do not has any partitioned call link to net output.");
  auto netoutput_node = root_graph->AddNode(netoutput_op);
  GE_ASSERT_NOTNULL(netoutput_node, "[Add][Node] failed, graph:%s", root_graph->GetName().c_str());
  // link all data anchor to net output
  int32_t input_index = 0;
  for (const auto &partitioned_call_node : partitioned_call_nodes_link_data) {
    for (const auto &out_data_anchor : partitioned_call_node->GetAllOutDataAnchors()) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(out_data_anchor, netoutput_node->GetInDataAnchor(input_index)),
                              "[Add][Edge] failed from node:%s:%d to netoutput:%d in graph:%s",
                              partitioned_call_node->GetNamePtr(), AnchorUtils::GetIdx(out_data_anchor), input_index,
                              root_graph->GetName().c_str());
      input_index++;
    }
  }
  // link all control anchor to net output
  for (const auto &partitioned_call_node : partitioned_call_nodes_link_control) {
    GE_ASSERT_GRAPH_SUCCESS(
        GraphUtils::AddEdge(partitioned_call_node->GetOutControlAnchor(), netoutput_node->GetInControlAnchor()),
        "[Add][CtrEdge] failed from node:%s to netoutput in graph:%s", partitioned_call_node->GetNamePtr(),
        root_graph->GetName().c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::GraphToSubgraphsByDeviceMesh(const ComputeGraphPtr &hete_root_graph,
                                                         std::vector<ComputeGraphPtr> &subgraphs) {
  const auto *device_mapping = hete_root_graph->GetExtAttr<DeviceMapping>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  // 1.collect all deployed devices
  std::set<std::vector<int32_t>> collected_deployed_devices;
  GE_ASSERT_SUCCESS(CollectDeployedDevices(*device_mapping, hete_root_graph, collected_deployed_devices),
                    "[Collect][DeployedDevices] failed, hete_root_graph = %s", hete_root_graph->GetName().c_str());
  for (const auto &device_index : collected_deployed_devices) {
    // 2.copy root graph for crop
    auto copy_root_graph = CreateGraphByDeviceIndex(device_index, hete_root_graph->GetName());
    GE_CHECK_NOTNULL(copy_root_graph);
    // do not copy subgraph
    GraphFilter graph_filter = [](const Node &, const char_t *, const ComputeGraphPtr &) -> bool { return false; };
    GE_ASSERT_GRAPH_SUCCESS(
        GraphUtils::CopyComputeGraph(hete_root_graph, nullptr, graph_filter, nullptr, copy_root_graph),
        "[Copy][Graph] src graph = %s, dst graph = %s failed", hete_root_graph->GetName().c_str(),
        copy_root_graph->GetName().c_str());
    // Note: copy graph may miss subgraph instance name, need fill empty subgraphs
    std::vector<ComputeGraphPtr> tmp_subgraphs;
    GE_ASSERT_SUCCESS(FillEmptyGraphInCopyRootGraph(hete_root_graph, copy_root_graph, tmp_subgraphs),
                      "[Fill][EmptyGraph] failed, hete_root_graph = %s, copy_root_graph = %s",
                      hete_root_graph->GetName().c_str(), copy_root_graph->GetName().c_str());
    // 3.record node to keep
    std::set<std::string> names_to_keep;
    std::vector<NodePtr> partitioned_call_nodes;
    GE_ASSERT_SUCCESS(RecordKeptNodesOnHeteRootGraph(hete_root_graph, device_index, *device_mapping, names_to_keep,
                                                     partitioned_call_nodes));
    // 4.unlink node which need to crop on crop root graph
    UnlinkCroppedNode(copy_root_graph, names_to_keep);
    // 5.do prune pass for crop graph
    GE_CHK_STATUS_RET(PrunePass().Run(copy_root_graph), "Failed to run prune pass, graph = %s",
                      copy_root_graph->GetName().c_str());
    // remove tmp subgraphs in case AddGraph report error
    for (const auto &tmp_subgraph : tmp_subgraphs) {
      GE_ASSERT_GRAPH_SUCCESS(copy_root_graph->RemoveSubGraph(tmp_subgraph));
    }
    // 6.update deployed subgraph's parent graph and parent node to copy graph and copy node
    GE_ASSERT_SUCCESS(UpdateKeptSubgraphParent(partitioned_call_nodes, hete_root_graph, copy_root_graph));
    // 7.replace NetOutput, link data/control anchor
    auto direct_nodes = copy_root_graph->GetDirectNode();
    std::for_each(direct_nodes.begin(), direct_nodes.end(), [copy_root_graph](const NodePtr &node) -> graphStatus {
      if (node->GetType() == NETOUTPUT) {
        GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(copy_root_graph, node),
                                "[Remove][Node] %s of graph:%s failed", node->GetNamePtr(),
                                copy_root_graph->GetName().c_str());
      }
      return GRAPH_SUCCESS;
    });
    GE_ASSERT_SUCCESS(CreateNetOutputOnHeterogeneousRootGraph(copy_root_graph));
    subgraphs.emplace_back(copy_root_graph);
  }
  return SUCCESS;
}

bool TensorParallelUtils::IsConstWeightHashConflict(const GeTensorPtr &cur_tensor, const NodePtr &cur_constant_node,
                                                    const std::vector<NodePtr> &same_hash_constant_nodes,
                                                    NodePtr &reuse_const_node) {
  // hash same, check hash conflict
  for (const auto &exist_const_node : same_hash_constant_nodes) {
    const auto &exist_weight = ge::OpDescUtils::MutableWeights(exist_const_node);
    // exist_weight has been check, not need check again
    const auto &exist_ge_tensor = exist_weight[0];
    const size_t exist_tensor_length = exist_ge_tensor->GetData().GetSize();
    if (exist_tensor_length != cur_tensor->GetData().GetSize()) {
      GELOGI("Hash conflict happen, node:%s, exist node:%s, exist_tensor_length:%zu, tensor_length:%zu",
             cur_constant_node->GetNamePtr(), exist_const_node->GetNamePtr(), exist_tensor_length,
             cur_tensor->GetData().GetSize());
      continue;
    }
    if ((memcmp(exist_ge_tensor->GetData().GetData(), cur_tensor->GetData().GetData(), exist_tensor_length) == 0)) {
      GELOGI("Check files with same content success, can be reuse, node:%s, exist node:%s",
             cur_constant_node->GetNamePtr(), exist_const_node->GetNamePtr());
      reuse_const_node = exist_const_node;
      return false;
    }
  }
  return true;
}

Status TensorParallelUtils::SetReusedExternalWeightAttr(const NodePtr &constant_node, const NodePtr &reuse_const_node,
                                                        const size_t weight_size,
                                                        std::set<std::string> &reuse_weight_paths) {
  // delete ATTR_NAME_WEIGHTS, as only reuse node need dump weight
  const auto &constant_op = constant_node->GetOpDesc();
  GE_ASSERT_TRUE(AttrUtils::SetBool(constant_op, ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT, true),
                 "[Set][Attr] %s to op:%s failed.", ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT.c_str(),
                 constant_op->GetNamePtr());
  // reuse weight and fresh attribute
  GE_ASSERT_TRUE(ge::AttrUtils::SetInt(constant_op, ge::ATTR_NAME_LENGTH, weight_size),
                 "SetInt attribute of %s for op:%s failed.", ge::ATTR_NAME_LENGTH.c_str(), constant_op->GetNamePtr());
  // Note: path name should keep same as Graph::SaveToFile
  // relative path: air_weight/{model_name}/{op_type}_{regulated_graph_name}_{regulated_node_name}_file
  const auto &reuse_graph = reuse_const_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(reuse_graph);
  const auto &root_graph = GraphUtils::FindRootGraph(reuse_graph);
  GE_ASSERT_NOTNULL(root_graph);
  const auto &reuse_op = reuse_const_node->GetOpDesc();
  GE_ASSERT_NOTNULL(reuse_op);
  std::string regulated_model_name = ge::GetRegulatedName(root_graph->GetName());
  std::string regulated_op_tag =
      ge::GetRegulatedName(reuse_op->GetType() + "_" + reuse_graph->GetName() + "_" + reuse_op->GetName());
  const std::string offset_path = kTmpWeight + regulated_model_name + "/";
  std::string file_location = offset_path + "/" + regulated_op_tag + "_file";
  (void)reuse_weight_paths.insert(offset_path);
  GE_ASSERT_TRUE(ge::AttrUtils::SetStr(constant_op, ge::ATTR_NAME_LOCATION, file_location),
                 "SetStr attribute of %s failed.", ge::ATTR_NAME_LOCATION.c_str());
  const auto &cur_graph = constant_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(cur_graph);
  const auto &cur_root_graph = GraphUtils::FindRootGraph(cur_graph);
  GE_ASSERT_NOTNULL(cur_root_graph);
  GELOGI(
      "Set weight attribute on [node:%s,graph:%s,root_graph:%s] for reuse of weight[node:%s,graph:%s,root_graph:%s], "
      "length:%zu, offset_path:%s, regulated_op_tag:%s",
      constant_node->GetNamePtr(), cur_graph->GetName().c_str(), cur_root_graph->GetName().c_str(),
      reuse_const_node->GetNamePtr(), reuse_graph->GetName().c_str(), root_graph->GetName().c_str(), weight_size,
      offset_path.c_str(), regulated_op_tag.c_str());
  return SUCCESS;
}

Status TensorParallelUtils::ReuseWeightConstantNodesOnSameHash(
    const NodePtr &constant_node, const GeTensorPtr &tensor,
    std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes,
    std::map<NodePtr, NodePtr> &node_to_exist_node, std::set<std::string> &reuse_weight_paths) {
  for (auto &graph_to_constant_nodes : graphs_to_constant_nodes) {
    // hash same, check hash conflict
    NodePtr reuse_const_node;
    if (TensorParallelUtils::IsConstWeightHashConflict(tensor, constant_node, graph_to_constant_nodes.second,
                                                       reuse_const_node)) {
      // hash same but context is not same, should save constant_node_to_check to list
      GE_ASSERT_NOTNULL(constant_node->GetOwnerComputeGraph(), "[Check][Param] failed, constant_node = %s",
                        constant_node->GetNamePtr());
      auto cur_root_graph = GraphUtils::FindRootGraph(constant_node->GetOwnerComputeGraph());
      GE_ASSERT_NOTNULL(cur_root_graph, "[Check][Param] failed, constant_node = %s", constant_node->GetNamePtr());
      GELOGI("Weight:%s of graph:%s can not be reuse as value is not same.", constant_node->GetNamePtr(),
             cur_root_graph->GetName().c_str());
      graph_to_constant_nodes.second.emplace_back(constant_node);
    } else {
      // hash same and context same, reuse exist node
      node_to_exist_node[constant_node] = reuse_const_node;
      const size_t weight_size = tensor->GetData().GetSize();
      GE_ASSERT_SUCCESS(SetReusedExternalWeightAttr(constant_node, reuse_const_node, weight_size, reuse_weight_paths),
                        "[Set][ReusedExternalWeightAttr] current node:%s, reuse_const_node:%s, weight_size:%zu failed.",
                        constant_node->GetNamePtr(), reuse_const_node->GetNamePtr(), weight_size);
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::MakeSureReuseNodeDumpWeight(const std::set<NodePtr> &first_record_nodes) {
  for (const auto &first_record_node : first_record_nodes) {
    const auto &first_record_op = first_record_node->GetOpDesc();
    if (first_record_op->HasAttr(ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT)) {
      GE_ASSERT_GRAPH_SUCCESS(first_record_op->DelAttr(ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT),
                              "[Del][Attr] %s to op:%s failed.", ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT.c_str(),
                              first_record_op->GetNamePtr());
      GELOGI("Del attr ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT for op:%s:graph:%s successfully.",
             first_record_node->GetNamePtr(), first_record_node->GetOwnerComputeGraph()->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::ReuseWeightByGraphsConstantNodes(
    const std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes,
    std::set<std::string> &reuse_weight_paths) {
  std::map<std::string, std::map<ComputeGraphPtr, std::vector<NodePtr>>> hashes_to_graph_constant_nodes;
  std::map<NodePtr, NodePtr> node_to_exist_node;
  std::set<std::string> file_paths;
  std::set<NodePtr> first_record_nodes;
  for (const auto &item : graphs_to_constant_nodes) {
    const auto &cur_root_graph = item.first;
    for (const auto &constant_node : item.second) {
      const auto &weight = OpDescUtils::MutableWeights(constant_node);
      if (weight.empty() || weight[0]->GetTensorDesc().GetShape().IsEmptyTensor()) {
        GELOGW("Node:%s has empty tensor, skip conversion.", constant_node->GetName().c_str());
        continue;
      }
      const auto &tensor = weight[0];
      GE_CHECK_NOTNULL(tensor, "[Check][Tensor] of op:%s failed.", constant_node->GetNamePtr());
      const size_t weight_size = tensor->GetData().GetSize();
      const auto file_buff_len = std::min(weight_size, static_cast<size_t>(kBlockSize));
      const std::string buff_str(tensor->GetData().GetData(), tensor->GetData().GetData() + file_buff_len);
      const std::string hash_value = std::to_string(std::hash<std::string>{}(buff_str));
      auto iter = hashes_to_graph_constant_nodes.find(hash_value);
      if (iter == hashes_to_graph_constant_nodes.cend()) {
        hashes_to_graph_constant_nodes[hash_value][cur_root_graph].emplace_back(constant_node);
        node_to_exist_node[constant_node] = constant_node;
        first_record_nodes.insert(constant_node);
        const auto &cur_graph = constant_node->GetOwnerComputeGraph();
        GE_ASSERT_NOTNULL(cur_graph);
        GELOGI("Set weight attribute on [node:%s,cur_graph:%s,root_graph:%s] length:%zu, hash value:%s",
               constant_node->GetNamePtr(), cur_graph->GetName().c_str(), cur_root_graph->GetName().c_str(),
               weight_size, hash_value.c_str());
      } else {
        // hash same, check other compute graph constant node(weight can not be reused on same graph)
        GE_ASSERT_SUCCESS(ReuseWeightConstantNodesOnSameHash(constant_node, tensor, iter->second, node_to_exist_node,
                                                             reuse_weight_paths),
                          "[ReuseWeightConstantNodes][OnSameHash] failed, hash:%s", hash_value.c_str());
      }
    }
  }
  GE_ASSERT_SUCCESS(MakeSureReuseNodeDumpWeight(first_record_nodes));
  return SUCCESS;
}

Status TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(const ComputeGraphPtr &root_graph) {
  for (const auto &node : root_graph->GetDirectNode()) {
    if (node->GetType() != PARTITIONEDCALL) {
      continue;
    }
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    GE_ASSERT_TRUE(!subgraph_names.empty(), "[Get][SubgraphInstanceNames] failed, node:%s", node->GetNamePtr());
    const auto &tp_root_graph = root_graph->GetSubgraph(subgraph_names[0]);
    GE_ASSERT_NOTNULL(tp_root_graph, "[Get][SubRootGraph] %s from %s failed.", subgraph_names[0].c_str(),
                      root_graph->GetName().c_str());
    GE_ASSERT_SUCCESS(TensorParallelUtils::ChangeSubgraphsOwnerShip(root_graph, tp_root_graph, tp_root_graph),
        "[Sink][Subgraph] subgraphs in graph[%s] from %s into %s failed.", tp_root_graph->GetName().c_str(),
        root_graph->GetName().c_str(), tp_root_graph->GetName().c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::RecoverShardedGraphs(const ComputeGraphPtr &root_graph) {
  // only graph created by ShardGraphs need load mode
  bool is_shard_graph_for_load = true;
  (void)AttrUtils::GetBool(root_graph, ge::ATTR_NAME_IS_SHARD_GRAPH_FOR_LOAD, is_shard_graph_for_load);
  GE_ASSERT_TRUE(is_shard_graph_for_load, "root_graph:%s is not shard graph for load", root_graph->GetName().c_str());
  std::string graph_deploy_mode = kMasterSlaveMode;
  std::string deploy_mode = kMasterSlaveMode;
  // make sure deploy mode equal to graph deploy mode
  (void)AttrUtils::GetStr(root_graph, ATTR_NAME_GRAPH_MODEL_DEPLOY_MODE, graph_deploy_mode);
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  GE_ASSERT_TRUE(deploy_mode == graph_deploy_mode, "graph_deploy_mode:%s is not equal to deploy_mode:%s, graph:%s.",
                 graph_deploy_mode.c_str(), deploy_mode.c_str(), root_graph->GetName().c_str());
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::DeserializeExtAttrsFromShardGraph(root_graph),
                    "[Deserialize][ExtAttrsFromShardGraph] graph = %s failed.", root_graph->GetName().c_str());
  GraphDeploymentOptimizerImpl::RecoverInitGraphOption(root_graph);
  return SUCCESS;
}

bool TensorParallelUtils::IsParallelPartitioned(const ComputeGraphPtr &graph) {
  bool is_parallel_sharded = false;
  (void)AttrUtils::GetBool(graph, ATTR_NAME_PARALLEL_SHARDED, is_parallel_sharded);
  return is_parallel_sharded;
}

Status TensorParallelUtils::CacheConstWeight(const ComputeGraphPtr &graph,
                                             std::map<std::string, GeTensor> &weight_map) {
  for (const auto &node : graph->GetAllNodes()) {
    if (NodeUtils::IsConst(*node) && (node->GetOpDesc()->HasAttr(ATTR_NAME_WEIGHTS))) {
      ConstGeTensorPtr weight;
      GE_ASSERT_TRUE(AttrUtils::GetTensor(node->GetOpDesc(), ATTR_NAME_WEIGHTS, weight));
      GE_CHECK_NOTNULL(weight);
      weight_map.emplace(node->GetName(), *weight);
      (void)node->GetOpDesc()->DelAttr(ATTR_NAME_WEIGHTS);
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::AddSubGraphNetOutputToRootGraph(const ComputeGraphPtr &root_graph,
                                                            const NodePtr &sub_net_output, NodePtr &root_net_output) {
  bool need_link_data_anchor = false;
  if (root_net_output == nullptr) {
    need_link_data_anchor = true;
    root_net_output = root_graph->AddNode(sub_net_output->GetOpDesc());
    GE_CHECK_NOTNULL(root_net_output);
  }
  for (const auto &in_anchor : sub_net_output->GetAllInAnchors()) {
    GE_CHECK_NOTNULL(in_anchor);
    for (const auto &peer_out_anchor : in_anchor->GetPeerAnchors()) {
      GE_CHECK_NOTNULL(peer_out_anchor);
      const auto &in_node = peer_out_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(in_node);
      const auto &root_in_node = root_graph->FindNode(in_node->GetName());
      GE_CHECK_NOTNULL(root_in_node);
      if (need_link_data_anchor) {
        const auto &root_peer_out_anchor = root_in_node->GetOutAnchor(peer_out_anchor->GetIdx());
        GE_CHECK_NOTNULL(root_peer_out_anchor);
        const auto &root_in_anchor = root_net_output->GetInAnchor(in_anchor->GetIdx());
        if (!root_peer_out_anchor->IsLinkedWith(root_in_anchor)) {
          GE_ASSERT_SUCCESS(GraphUtils::AddEdge(root_peer_out_anchor, root_in_anchor));
        }
      } else {
        const auto &root_peer_out_control_anchor = root_in_node->GetOutControlAnchor();
        GE_CHECK_NOTNULL(root_peer_out_control_anchor);
        const auto &root_in_control_anchor = root_net_output->GetInControlAnchor();
        if (!root_peer_out_control_anchor->IsLinkedWith(root_in_control_anchor)) {
          GE_ASSERT_SUCCESS(GraphUtils::AddEdge(root_peer_out_control_anchor, root_in_control_anchor));
        }
      }
    }
  }
  return SUCCESS;
}

Status TensorParallelUtils::AddSubGraphPartitionedCallToRootGraph(const ComputeGraphPtr &root_graph,
                                                                  const ComputeGraphPtr &sub_graph,
                                                                  const NodePtr &sub_pc_node) {
  auto partitioned_call = root_graph->AddNode(sub_pc_node->GetOpDesc());
  GE_CHECK_NOTNULL(partitioned_call);
  for (const auto &in_anchor : sub_pc_node->GetAllInAnchors()) {
    GE_CHECK_NOTNULL(in_anchor);
    for (const auto &peer_out_anchor : in_anchor->GetPeerAnchors()) {
      if (peer_out_anchor == nullptr) {
        continue;
      }
      const auto &in_node = peer_out_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(in_node);
      const auto &root_in_node = root_graph->FindNode(in_node->GetName());
      GE_CHECK_NOTNULL(root_in_node);
      const auto &root_peer_out_anchor = root_in_node->GetOutAnchor(peer_out_anchor->GetIdx());
      GE_CHECK_NOTNULL(root_peer_out_anchor);
      const auto &root_in_anchor = partitioned_call->GetInAnchor(in_anchor->GetIdx());
      if (!root_peer_out_anchor->IsLinkedWith(root_in_anchor)) {
        GE_ASSERT_SUCCESS(GraphUtils::AddEdge(root_peer_out_anchor, root_in_anchor));
      }
    }
  }
  GE_ASSERT_SUCCESS(UpdateKeptSubgraphParent({sub_pc_node}, sub_graph, root_graph));
  return SUCCESS;
}

Status TensorParallelUtils::SubgraphsToGraphByDeviceMesh(const std::vector<ComputeGraphPtr> &subgraphs,
                                                         ComputeGraphPtr &hete_root_graph) {
  GE_TRACE_START(SubgraphsToGraphByDeviceMesh);
  GE_ASSERT_TRUE(!subgraphs.empty());
  ComputeGraphPtr root_graph = MakeShared<ComputeGraph>(subgraphs[0]->GetName());
  GE_CHECK_NOTNULL(root_graph);
  std::map<std::string, NodePtr> root_graph_data_nodes;
  NodePtr root_graph_net_output;
  for (const auto &subgraph : subgraphs) {
    for (const auto &node : subgraph->GetDirectNode()) {
      const auto &node_type = node->GetType();
      if (OpTypeUtils::IsDataNode(node_type)) {
        const auto &data_name = node->GetName();
        if (root_graph_data_nodes.count(data_name) == 0U) {
          auto data_node = root_graph->AddNode(node->GetOpDesc());
          GE_CHECK_NOTNULL(data_node);
          root_graph_data_nodes[data_name] = data_node;
        }
        continue;
      }
      if (node_type == NETOUTPUT) {
        GE_ASSERT_SUCCESS(AddSubGraphNetOutputToRootGraph(root_graph, node, root_graph_net_output),
                          "Failed to add subgraph netoutput to root graph, graph:%s", subgraph->GetName().c_str());
        continue;
      }
      if (node_type == PARTITIONEDCALL) {
        GE_ASSERT_SUCCESS(AddSubGraphPartitionedCallToRootGraph(root_graph, subgraph, node),
                          "Failed to add partitioned call to root graph, graph:%s", subgraph->GetName().c_str());
      }
    }
  }
  root_graph->SetSessionID(subgraphs[0]->GetSessionID());
  root_graph->SetGraphID(subgraphs[0]->GetGraphID());
  (void)AttrUtils::SetBool(root_graph, ATTR_NAME_PARALLEL_SHARDED, true);
  GE_ASSERT_SUCCESS(UpdateRootGraphExtAttrs(root_graph, subgraphs));
  GE_ASSERT_SUCCESS(root_graph->TopologicalSorting());
  GE_DUMP(root_graph, "MergedTpPartitionGraph");
  hete_root_graph = std::move(root_graph);
  GE_COMPILE_TRACE_TIMESTAMP_END(SubgraphsToGraphByDeviceMesh, "SubgraphsToGraphByDeviceMesh");
  return SUCCESS;
}

Status TensorParallelUtils::NormalizeDeviceMapping(const ComputeGraphPtr &compute_graph) {
  auto *device_mapping = compute_graph->GetExtAttr<DeviceMapping>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  std::map<DeviceIndex, std::vector<int>> valid_device_mapping;
  auto *exec_runtime = ExecutionRuntime::GetInstance();
  if (exec_runtime != nullptr) {
    for (const auto &device_index_and_device_id : *device_mapping) {
      std::string logic_device_id =
          StrJoin(device_index_and_device_id.second.begin(), device_index_and_device_id.second.end(), ":");
      exec_runtime->GetModelDeployer().GetValidLogicDeviceId(logic_device_id);
      std::vector<int32_t> valid_device_id_vec;
      const int32_t kBaseDecimal = 10;
      for (const auto &device_id_str : StringUtils::Split(logic_device_id, ':')) {
        valid_device_id_vec.emplace_back(static_cast<int32_t>(strtol(device_id_str.c_str(), nullptr, kBaseDecimal)));
      }
      valid_device_mapping[device_index_and_device_id.first] = std::move(valid_device_id_vec);
    }
    GE_CHK_BOOL_RET_STATUS(compute_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, valid_device_mapping),
                           FAILED, "Failed to set attr %s", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  }
  return SUCCESS;
}

Status TensorParallelUtils::UpdateRootGraphExtAttrs(const ComputeGraphPtr &root_graph,
                                                    const std::vector<ComputeGraphPtr> &subgraphs) {
  std::string shard_graph_ext_attr;
  GE_ASSERT_TRUE(!subgraphs.empty());
  const auto &subgraph = subgraphs[0];
  (void)AttrUtils::GetStr(subgraph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, shard_graph_ext_attr);
  GE_ASSERT_TRUE(!shard_graph_ext_attr.empty());
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, shard_graph_ext_attr);

  const auto *device_mapping = subgraph->GetExtAttr<DeviceMapping>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_ASSERT_NOTNULL(device_mapping);
  GE_ASSERT_TRUE(root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, *device_mapping));
  const auto *group_name_to_dev_ids = subgraph->GetExtAttr<HcomGroups>(ATTR_NAME_HCOM_GROUPS);
  GE_ASSERT_NOTNULL(group_name_to_dev_ids);
  GE_ASSERT_TRUE(root_graph->SetExtAttr(ATTR_NAME_HCOM_GROUPS, *group_name_to_dev_ids));
  const auto *graph_names_to_endpoints = subgraph->GetExtAttr<ModelsEvents>(ATTR_NAME_MODEL_EVENTS);
  GE_ASSERT_NOTNULL(graph_names_to_endpoints, "Failed to get attr %s", ATTR_NAME_MODEL_EVENTS.c_str());
  GE_ASSERT_TRUE(root_graph->SetExtAttr(ATTR_NAME_MODEL_EVENTS, *graph_names_to_endpoints));
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge
