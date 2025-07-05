/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/npu/npu_process_node_engine.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "common/util/error_manager/error_manager.h"
#include "common/util/trace_manager/trace_manager.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "framework/common/debug/ge_log.h"
#include "dflow/compiler/npu/npu_process_node_engine_impl.h"
#include "dflow/compiler/partition/parallel_partition/parallel_partitioner.h"
#include "graph/partition/base_partitioner.h"

namespace ge {
Status NPUProcessNodeEngine::Initialize(const std::map<std::string, std::string> &options) {
  (void) options;
  engine_id_ = GetEngineName(nullptr);
  return SUCCESS;
}

Status NPUProcessNodeEngine::Finalize() {
  return SUCCESS;
}

Status NPUProcessNodeEngine::AddGraph(const ComputeGraphPtr &compute_graph,
                                      const map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(engine_impl_);
  return engine_impl_->AddGraph(compute_graph, options);
}

Status NPUProcessNodeEngine::RemoveGraph(const uint32_t graph_id) {
  GE_CHECK_NOTNULL(engine_impl_);
  return engine_impl_->RemoveGraph(graph_id);
}

Status NPUProcessNodeEngine::ParallelPartition(ComputeGraphPtr &compute_graph) {
  // reassign subgraph id
  GE_CHECK_NOTNULL(engine_impl_);
  // all subgraph should be unfold
  ParallelPartitioner partitioner(compute_graph);
  const auto ret = partitioner.Partition();
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND, SUSPEND,
                                 "[Call][ParallelPartition] returned SUSPEND, graph = %s",
                                 compute_graph->GetName().c_str());
  GE_CHK_STATUS_RET(ret, "[Call][ParallelPartition] failed, graph = %s.", compute_graph->GetName().c_str());
  compute_graph = partitioner.GetRootGraph();
  GE_DUMP(compute_graph, "AfterParallelPartitioner");
  if (IsPartitioned(compute_graph)) {
    GELOGI("graph %s is parallel partitioned", compute_graph->GetName().c_str());
    return SUCCESS;
  }

  GELOGI("graph %s is not parallel partitioned", compute_graph->GetName().c_str());
  return NOT_CHANGED;
}

bool NPUProcessNodeEngine::IsPartitioned(const ComputeGraphPtr &compute_graph) {
  bool partitioned = false;
  (void) AttrUtils::GetBool(compute_graph, ATTR_NAME_PARALLEL_SHARDED, partitioned);
  return partitioned;
}

Status NPUProcessNodeEngine::OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) {
  GE_CHECK_NOTNULL(engine_impl_);
  return engine_impl_->OptimizeGraph(inputs, compute_graph);
}

Status NPUProcessNodeEngine::BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) {
  GE_CHECK_NOTNULL(engine_impl_);
  GE_CHK_STATUS_RET(engine_impl_->BuildGraph(compute_graph, model),
                    "Failed to build graph, graph = %s",
                    compute_graph->GetName().c_str());
  if (model != nullptr) {
    auto ge_submodel = std::dynamic_pointer_cast<GeRootModel>(model);
    GE_CHECK_NOTNULL(ge_submodel);
    std::string logic_dev_id;
    if (AttrUtils::GetStr(compute_graph, ATTR_NAME_LOGIC_DEV_ID, logic_dev_id)) {
      GE_CHK_STATUS_RET(ge_submodel->SetLogicDeviceId(logic_dev_id), "Failed to set logic device id");
      GELOGD("submodel = %s, logic device id = %s", ge_submodel->GetModelName().c_str(), logic_dev_id.c_str());
    }
    std::string redundant_logic_dev_id;
    if (AttrUtils::GetStr(compute_graph, ATTR_NAME_REDUNDANT_LOGIC_DEV_ID, redundant_logic_dev_id)) {
      GE_CHK_STATUS_RET(ge_submodel->SetRedundantLogicDeviceId(redundant_logic_dev_id),
        "Failed to set redundant logic device id");
      GELOGD("submodel = %s, redundant logic device id = %s", ge_submodel->GetModelName().c_str(),
        redundant_logic_dev_id.c_str());
    }
  }
  return SUCCESS;
}

const std::string &NPUProcessNodeEngine::GetEngineName(const NodePtr &node_ptr) const {
  (void) node_ptr;
  return PNE_ID_NPU;
}

void NPUProcessNodeEngine::SetImpl(ProcessNodeEngineImplPtr impl) {
  impl_ = impl;
  engine_impl_ = dynamic_cast<NpuProcessNodeEngineImpl *>(impl_.get());
}

REGISTER_PROCESS_NODE_ENGINE(PNE_ID_NPU, NPUProcessNodeEngine);
}  // namespace ge
