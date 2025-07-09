/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "parallel_partitioner.h"
#include "ge/ge_api_types.h"
#include "graph/ge_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/debug/log.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "common/util/trace_manager/trace_manager.h"
#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_partitioner.h"
#include "dflow/compiler/partition/pipeline_partition/pipeline_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "plugin/graph_optimize/semi_auto_graph_optimize_strategy.h"

namespace ge {
Status ParallelPartitioner::CloneParallelPartitionAttr(const ComputeGraphPtr &graph) {
  auto parallel_pipeline_parent_node = graph->GetParentNode();
  if (parallel_pipeline_parent_node == nullptr) {
    return SUCCESS;
  }
  std::string logic_dev_id;
  GE_CHK_BOOL_RET_STATUS(
      AttrUtils::GetStr(parallel_pipeline_parent_node->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
      PARAM_INVALID, "[Get][Str] attribute %s of node %s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(),
      parallel_pipeline_parent_node->GetName().c_str());
  int32_t order_id;
  GE_CHK_BOOL_RET_STATUS(
      AttrUtils::GetInt(parallel_pipeline_parent_node->GetOpDesc(), ATTR_NAME_STAGE_ORDER_ID, order_id), PARAM_INVALID,
      "[Get][Str] attribute %s of node %s failed.", ATTR_NAME_STAGE_ORDER_ID.c_str(),
      parallel_pipeline_parent_node->GetName().c_str());
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == PARTITIONEDCALL) {
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id), PARAM_INVALID,
                             "[Set][Str] attribute %s of node %s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(),
                             node->GetName().c_str());
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(node->GetOpDesc(), ATTR_NAME_STAGE_ORDER_ID, order_id), PARAM_INVALID,
                             "[Set][Int] attribute %s of node %s failed.", ATTR_NAME_STAGE_ORDER_ID.c_str(),
                             node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status ParallelPartitioner::PipelinePartition(bool &is_pipeline_partitioned) {
  std::vector<ComputeGraphPtr> subgraphs = {root_graph_};
  if (IsPartitioned()) {
    subgraphs = root_graph_->GetAllSubgraphs();
  }
  for (const auto &pipeline_subgraph : subgraphs) {
    GE_CHK_STATUS_RET(DoPipelinePartition(pipeline_subgraph, is_pipeline_partitioned),
                      "[Call][DoPipelinePartition] failed, graph[%s].", pipeline_subgraph->GetName().c_str());
    if (is_pp_partitioned_) {
      // set parallel pipeline stage attribute
      GE_CHK_STATUS_RET(CloneParallelPartitionAttr(pipeline_subgraph),
                        "[Call][CloneParallelPartitionAttr] failed, graph[%s].", pipeline_subgraph->GetName().c_str());
    }
    if (is_pipeline_partitioned) {
      // unfold parallel pipeline partition graphs
      GE_CHK_STATUS_RET(GraphUtils::UnfoldSubgraph(pipeline_subgraph, nullptr),
                        "[Call][UnfoldGraph] failed, graph[%s].", pipeline_subgraph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status ParallelPartitioner::FlowGraphPartition(bool is_pipeline_partitioned, bool &is_flow_graph_partitioned) {
  std::vector<ComputeGraphPtr> subgraphs = {root_graph_};
  if (IsPartitioned() || is_pipeline_partitioned) {
    subgraphs = root_graph_->GetAllSubgraphs();
  }
  for (const auto &flow_subgraph : subgraphs) {
    GE_CHK_STATUS_RET(DoFlowGraphPartition(flow_subgraph, is_flow_graph_partitioned),
                      "[Call][DoFlowGraphPartition] failed. graph[%s]", flow_subgraph->GetName().c_str());
    if (is_pp_partitioned_) {
      // set parallel pipeline stage attribute
      GE_CHK_STATUS_RET(CloneParallelPartitionAttr(flow_subgraph),
                        "[Call][CloneParallelPartitionAttr] failed, graph[%s].", flow_subgraph->GetName().c_str());
    }
    if (is_flow_graph_partitioned) {
      // unfold parallel pipeline partition graphs
      GE_CHK_STATUS_RET(GraphUtils::UnfoldSubgraph(flow_subgraph, nullptr), "[Call][UnfoldGraph] failed, graph[%s].",
                        flow_subgraph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status ParallelPartitioner::Partition() {
  GE_CHECK_NOTNULL(root_graph_);
  GE_ASSERT_GRAPH_SUCCESS(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph[%s]",
                          root_graph_->GetName().c_str());
  // 1.parallel pipeline partition
  const auto ret = DoParallelPartition();
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND,
                                 SUSPEND,
                                 "[Call][DoParallelPartition] returned SUSPEND, graph[%s]",
                                 root_graph_->GetName().c_str());
  GE_CHK_STATUS_RET(ret, "[Call][DoParallelPartition] failed, graph[%s]", root_graph_->GetName().c_str());

  // 2.pipeline partition
  bool is_pipeline_partitioned = false;
  GE_CHK_STATUS_RET(PipelinePartition(is_pipeline_partitioned), "[Call][PipelinePartition] failed, graph[%s]",
                    root_graph_->GetName().c_str());
  // 3.flow graph partition
  bool is_flow_graph_partitioned = false;
  GE_CHK_STATUS_RET(FlowGraphPartition(is_pipeline_partitioned, is_flow_graph_partitioned),
                    "[Call][FlowGraphPartition] failed, graph[%s]", root_graph_->GetName().c_str());
  bool is_any_partitioned = IsPartitioned() || is_pipeline_partitioned || is_flow_graph_partitioned;
  if (!is_any_partitioned) {
    GELOGD("Do not need any partition, graph %s.", root_graph_->GetName().c_str());
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(root_graph_),
                    "[Sink][Subgraph] for graph:%s failed.", root_graph_->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph %s.",
                          root_graph_->GetName().c_str());
  return SUCCESS;
}

Status ParallelPartitioner::DoParallelPartition() {
  // only support expert mode
  if (ParallelOptionParser::Instance().IsExpertPipeline()) {
    GELOGD("Pipeline parallel expert mode is enabled");
    GE_CHK_STATUS_RET(PartitionForPipelineParallel(is_pp_partitioned_),
                      "[Call][PipelinePartition] failed, graph %s.", root_graph_->GetName().c_str());
  } else {
    GELOGD("Pipeline parallel is not enabled");
  }
  return SUCCESS;
}

Status ParallelPartitioner::DoPipelinePartition(const ComputeGraphPtr &root_graph, bool &partitioned) {
  GE_TRACE_START(GraphPartitionPipeline);
  TraceOwnerGuard guard1("GE", "PipelinePartitioner", root_graph->GetName());
  GE_CHK_STATUS_RET(PipelinePartitioner(root_graph).Partition(), "[Call][Partition] for Graph:%s by pipeline Failed",
                    root_graph->GetName().c_str());
  GE_COMPILE_TRACE_TIMESTAMP_END(GraphPartitionPipeline, "OptimizeSubgraph::PipelinePartition");
  GE_DUMP(root_graph, "AfterPipelinePartition");
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetBool(root_graph, ATTR_NAME_PARALLEL_SHARDED, partitioned), PARAM_INVALID,
                         "[Get][Attr] parallel partitioned flag on root graph:%s failed.",
                         root_graph->GetName().c_str());
  return SUCCESS;
}

Status ParallelPartitioner::DoFlowGraphPartition(const ComputeGraphPtr &root_graph, bool &partitioned) {
  GE_TRACE_START(FlowGraphPartition);
  TraceOwnerGuard guard1("GE", "FlowGraphPartitioner", root_graph->GetName());
  GE_CHK_STATUS_RET(FlowGraphPartitioner(root_graph).Partition(), "[Call][Partition] for Graph:%s by flow graph Failed",
                    root_graph->GetName().c_str());
  GE_COMPILE_TRACE_TIMESTAMP_END(FlowGraphPartition, "OptimizeSubgraph::FlowGraphPartition");
  GE_DUMP(root_graph, "AfterFlowGraphPartition");
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetBool(root_graph, ATTR_NAME_PARALLEL_SHARDED, partitioned), PARAM_INVALID,
                         "[Get][Attr] parallel partitioned flag on root graph:%s failed.",
                         root_graph->GetName().c_str());
  return SUCCESS;
}

Status ParallelPartitioner::PartitionForPipelineParallel(bool &is_partitioned) {
  std::string pipeline_parallel_strategy = ParallelOptionParser::Instance().GetPipelineParallelStrategy();
  // do partition
  auto partition =
      ParallelPipelinePartitioner(root_graph_, pipeline_parallel_strategy,
                                  ParallelOptionParser::Instance().GetPipelineParallelGraphOption().is_auto);
  GE_CHK_STATUS_RET(partition.Partition(), "[Call][ParallelPipelinePartition] failed, graph %s.",
                    root_graph_->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, is_partitioned),
                         PARAM_INVALID, "[Get][Attr] parallel partitioned flag on root graph:%s failed.",
                         root_graph_->GetName().c_str());
  // verify pipe stages number
  auto &option_parser = ParallelOptionParser::Instance();
  if ((option_parser.GetPipelineParallelGraphOption().is_auto) &&
      (partition.GetPipeStagesNum() != option_parser.GetPipelineParallelGraphOption().pipe_stage_num)) {
    GELOGE(FAILED, "[Check][data] Got pipe num of parallel strategy %d is not equal to number of option %d",
           partition.GetPipeStagesNum(), option_parser.GetPipelineParallelGraphOption().pipe_stage_num);
    REPORT_CALL_ERROR("E19999",
                      "[Check][data] Got pipe num of parallel strategy %d is not equal to number of option %d",
                      partition.GetPipeStagesNum(), option_parser.GetPipelineParallelGraphOption().pipe_stage_num);
    return FAILED;
  }
  return SUCCESS;
}

const ComputeGraphPtr &ParallelPartitioner::GetRootGraph() const {
  return root_graph_;
}

bool ParallelPartitioner::IsPartitioned() const {
  return is_pp_partitioned_;
}

Status ParallelPartitioner::GraphParallelPartition(const std::map<std::string, std::string> &input_option,
                                                   ComputeGraphPtr &compute_graph,
                                                   bool &is_partitioned) {
  GELOGI("GraphParallelPartition start, graph = %s", compute_graph->GetName().c_str());
  auto &graph_parallel_option = ParallelOptionParser::Instance().MutableGraphParallelOption();
  bool need_graph_parallel_optimize = ParallelOptionParser::Instance().NeedGraphParallelOptimize();
  bool is_auto_pipeline = ParallelOptionParser::Instance().IsAutoPipeline();
  auto instance = SemiAutoGraphOptimizeStrategy::Create(graph_parallel_option.opt_level);
  GE_CHECK_NOTNULL(instance, "[Create][SemiAutoGraphOptimizeStrategy] failed, graph = %s.",
                   compute_graph->GetName().c_str());
  Status ret = NOT_CHANGED;
  if (is_auto_pipeline) {
    std::map<std::string, std::string> parallel_options = input_option;
    ParallelOptionParser::Instance().GetOptions(parallel_options);
    ret = instance->PipelineOptimize(input_option, graph_parallel_option, compute_graph);
    GE_CHK_BOOL_RET_STATUS(ret == NOT_CHANGED || ret == SUCCESS, FAILED,
                           "[Call][PipelineOptimize] returned failed, ret = %u, graph[%s]", ret,
                           compute_graph->GetName().c_str());
  }
  // pipeline do not set reshard, need call parallel optimize
  if (need_graph_parallel_optimize || is_auto_pipeline) {
    GE_DUMP(compute_graph, "BeforeGraphParallelOptimize");
    ret = instance->ParallelOptimize(input_option, graph_parallel_option, compute_graph);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND,
                                   SUSPEND,
                                   "[Call][GraphParallelOptimize] returned SUSPEND, graph[%s]",
                                   compute_graph->GetName().c_str());
    GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == NOT_CHANGED,
                                   NOT_CHANGED,
                                   "[Call][GraphParallelOptimize] returned NOT_CHANGED, graph[%s]",
                                   compute_graph->GetName().c_str());
    GE_CHK_STATUS_RET(ret, "[Call][GraphParallelOptimize] failed, graph[%s]", compute_graph->GetName().c_str());
    GELOGI("[Call][GraphParallelOptimize] success, graph = %s, buffer pool size = %u", compute_graph->GetName().c_str(),
           graph_parallel_option.data_parallel_option.model_weight_prefetch_buffer_size);
    GE_DUMP(compute_graph, "AfterGraphParallelOptimize");
  }
  is_partitioned = true;
  GELOGI("[%s] partition for tensor parallel succeeded.", compute_graph->GetName().c_str());
  return ret;
}
}  // namespace ge
