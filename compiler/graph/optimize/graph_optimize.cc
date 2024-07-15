/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/optimize/graph_optimize.h"

#include "graph/ge_context.h"
#include "graph/passes/standard_optimize/constant_folding/dimension_adjust_pass.h"
#include "inc/pass_manager.h"
#include "init/gelib.h"
#include "graph/partition/engine_place.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "common/util/trace_manager/trace_manager.h"
#include "common/checker.h"
#include "common/helper/model_parser_base.h"
#include "common/helper/model_helper.h"

namespace {
const char *const kVectorCore = "VectorCore";
const char *const kVectorEngine = "VectorEngine";
const char *const kAicoreEngine = "AIcoreEngine";
const char *const kHostCpuEngine = "DNN_VM_HOST_CPU";
}  // namespace

namespace ge {
GraphOptimize::GraphOptimize()
    : optimize_type_(domi::FrameworkType::TENSORFLOW),
      cal_config_(""),
      insert_op_config_(""),
      core_type_(""),
      exclude_engines_({kVectorEngine}) {}

void AddNodeInputProperty(const ComputeGraphPtr &compute_graph) {
  for (ge::NodePtr &node : compute_graph->GetDirectNode()) {
    auto node_op_desc = node->GetOpDesc();
    GE_IF_BOOL_EXEC(node_op_desc == nullptr, GELOGW("node_op_desc is nullptr!"); return;);
    auto in_control_anchor = node->GetInControlAnchor();
    std::vector<std::string> src_name_list;
    std::vector<std::string> input_name_list;
    std::vector<int64_t> src_index_list;
    GE_IF_BOOL_EXEC(
      in_control_anchor != nullptr, std::string src_name_temp; for (auto &out_control_anchor
                                                               : in_control_anchor->GetPeerOutControlAnchors()) {
        GE_IF_BOOL_EXEC(out_control_anchor == nullptr, GELOGW("out_control_anchor is nullptr!"); continue);
        ge::NodePtr src_node = out_control_anchor->GetOwnerNode();
        GE_IF_BOOL_EXEC(src_node == nullptr, GELOGW("src_node is nullptr!"); continue);
        src_name_temp = src_name_temp == "" ? src_node->GetName() : src_name_temp + ":" + src_node->GetName();
      } GE_IF_BOOL_EXEC(src_name_temp != "", src_name_list.emplace_back(src_name_temp);
                        node_op_desc->SetSrcName(src_name_list);))

    for (auto &in_data_anchor : node->GetAllInDataAnchors()) {
      GE_IF_BOOL_EXEC(in_data_anchor == nullptr, continue);
      auto peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
      GE_IF_BOOL_EXEC(peer_out_anchor == nullptr, continue);

      ge::NodePtr src_node = peer_out_anchor->GetOwnerNode();
      GE_IF_BOOL_EXEC(src_node == nullptr, continue);
      src_index_list = node_op_desc->GetSrcIndex();
      src_name_list.emplace_back(src_node->GetName());
      src_index_list.emplace_back(peer_out_anchor->GetIdx());
      node_op_desc->SetSrcName(src_name_list);
      node_op_desc->SetSrcIndex(src_index_list);
      GE_IF_BOOL_EXEC(!(node_op_desc->GetType() == NETOUTPUT && GetLocalOmgContext().type == domi::TENSORFLOW),
                      ge::NodePtr peer_owner_node = peer_out_anchor->GetOwnerNode();
                      GE_IF_BOOL_EXEC(peer_owner_node == nullptr, continue);
                      input_name_list.emplace_back(
                        peer_owner_node->GetName() +
                        (peer_out_anchor->GetIdx() == 0 ? "" : ": " + to_string(peer_out_anchor->GetIdx())));
                      node_op_desc->SetInputName(input_name_list);)
    }
  }
}

Status GraphOptimize::OptimizeSubGraph(ComputeGraphPtr &compute_graph, const std::string &engine_name) const {
  if (compute_graph == nullptr) {
    REPORT_INNER_ERROR("E19999", "Param compute_graph is nullptr, check invalid");
    GELOGE(GE_GRAPH_OPTIMIZE_COMPUTE_GRAPH_NULL, "[Check][Param] compute_graph is nullptr.");
    return GE_GRAPH_OPTIMIZE_COMPUTE_GRAPH_NULL;
  }

  std::vector<GraphOptimizerPtr> graph_optimizer;
  if (DNNEngineManager::GetInstance().IsEngineRegistered(engine_name)) {
    OpsKernelManager::GetInstance().GetGraphOptimizerByEngine(engine_name, graph_optimizer);
    AddNodeInputProperty(compute_graph);

    if (compute_graph->GetDirectNode().size() == 0) {
      GELOGW("[OptimizeSubGraph] compute_graph do not has any node.");
      return SUCCESS;
    }

    if (build_mode_ == BUILD_MODE_TUNING && (build_step_ == BUILD_STEP_AFTER_UB_MATCH
      || build_step_ == BUILD_STEP_AFTER_MERGE)) {
      for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
        TraceOwnerGuard guard("GE", "OptimizeFusedGraphAfterGraphSlice", compute_graph->GetName());
        Status ret = (*iter)->OptimizeFusedGraphAfterGraphSlice(*(compute_graph));
        if (ret != SUCCESS) {
          REPORT_INNER_ERROR("E19999", "Call OptimizeFusedGraphAfterGraphSlice failed, ret:%d, engine_name:%s, "
                             "graph_name:%s", ret, engine_name.c_str(),
                             compute_graph->GetName().c_str());
          GELOGE(ret, "[Call][OptimizeFusedGraphAfterGraphSlice] failed, ret:%d, engine_name:%s, graph_name:%s",
                 ret, engine_name.c_str(), compute_graph->GetName().c_str());
          return ret;
        }
      }
      return SUCCESS;
    }

    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      TraceOwnerGuard guard("GE", "OptimizeFusedGraph", compute_graph->GetName());
      Status ret = (*iter)->OptimizeFusedGraph(*(compute_graph));
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeFusedGraph failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, engine_name.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Optimize][FusedGraph] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, engine_name.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  } else {
    GELOGI("Engine: %s is not registered. do nothing in subGraph Optimize by ATC.", engine_name.c_str());
  }
  return SUCCESS;
}

Status GraphOptimize::OptimizeGraphInit(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);
  std::shared_ptr<GELib> instance_ptr = ge::GELib::GetInstance();
  if (instance_ptr == nullptr || !instance_ptr->InitFlag()) {
    REPORT_INNER_ERROR("E19999", "Gelib not init before, check invalid.");
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Get][GELib] Gelib not init before.");
    return GE_CLI_GE_NOT_INITIALIZED;
  }
  // init process for optimize graph every time because options may different in different build process
  // 当前引擎获取编译option是在OptimizeGraphPrepare接口中获取，该接口默认会过滤vector engine。
  // 当前出现问题场景是子图优化阶段因为算子融合直接选择了vector engine的场景，出现了vector engine获取不到编译option导致问题。
  // 当前决策新增OptimizeGraphInit接口，该接口不会过滤引擎，全部调用.这样获取到build option操作就从OptimizeGraphPrepare剥离。
  auto graph_optimizer = instance_ptr->OpsKernelManagerObj().GetAllGraphOptimizerObjsByPriority();
  GELOGD("OptimizeGraphInit by opskernel, num of graph_optimizer is %zu.", graph_optimizer.size());

  for (auto &iter : graph_optimizer) {
    GE_ASSERT_SUCCESS((iter.second)->OptimizeGraphInit(*compute_graph));
  }
  return SUCCESS;
}

Status GraphOptimize::OptimizeOriginalGraph(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);
  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  const bool hostExecFlag = GetContext().GetHostExecFlag();
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      if (hostExecFlag && (iter->first != kHostCpuEngine)) {
        // graph exec on host, no need OptimizeOriginalGraph for other engine.
        continue;
      }
      ret = (iter->second)->OptimizeOriginalGraph(*compute_graph);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeOriginalGraph failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, iter->first.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Optimize][OriginalGraph] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, iter->first.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::GetValidGraphOptimizer(
    std::vector<std::pair<std::string, GraphOptimizerPtr>> &valid_optimizer) const {
  std::shared_ptr<GELib> instance_ptr = ge::GELib::GetInstance();
  if (instance_ptr == nullptr || !instance_ptr->InitFlag()) {
    REPORT_INNER_ERROR("E19999", "Gelib not init before, check invalid.");
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Get][GELib] Gelib not init before.");
    return GE_CLI_GE_NOT_INITIALIZED;
  }

  auto graph_optimizer = instance_ptr->OpsKernelManagerObj().GetAllGraphOptimizerObjsByPriority();
  GELOGD("optimize by opskernel, num of graph_optimizer is %zu.", graph_optimizer.size());

  for (auto &iter : graph_optimizer) {
    if (IsExclude(iter.first) || (iter.second == nullptr)) {
      GELOGI("[OptimizeOriginalGraphJudgeInsert]: engine type will exclude: %s", iter.first.c_str());
      continue;
    }
    valid_optimizer.emplace_back(iter);
  }
  return SUCCESS;
}

Status GraphOptimize::OptimizeAfterGraphNormalization(const ComputeGraphPtr& compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);

  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret != SUCCESS) {
    return ret;
  }

  for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
    GELOGI("Begin to optimize whole graph by engine %s", iter->first.c_str());
    ret = (iter->second)->OptimizeAfterGraphNormalization(compute_graph);
    if (ret != SUCCESS) {
      REPORT_INNER_ERROR("E19999", "Call OptimizeAfterGraphNormalization failed, engine_name:%s, graph_name:%s",
                         iter->first.c_str(), compute_graph->GetName().c_str());
      GELOGE(ret, "[Call][OptimizeAfterGraphNormalization] failed, engine_name:%s, graph_name:%s",
             iter->first.c_str(), compute_graph->GetName().c_str());
      return ret;
    }
  }

  return ret;
}

Status GraphOptimize::OptimizeOriginalGraphJudgeInsert(const ComputeGraphPtr &compute_graph) const {
  GELOGD("OptimizeOriginalGraphJudgeInsert in");

  GE_CHECK_NOTNULL(compute_graph);
  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  const bool hostExecFlag = GetContext().GetHostExecFlag();
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      if (hostExecFlag && (iter->first != kHostCpuEngine)) {
        // graph exec on host, no need OptimizeOriginalGraphJudgeInsert for other engine.
        continue;
      }
      GELOGD("Begin to refine running format by engine %s for graph %s", iter->first.c_str(),
             compute_graph->GetName().c_str());
      ret = (iter->second)->OptimizeOriginalGraphJudgeInsert(*compute_graph);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeOriginalGraphJudgeInsert failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, iter->first.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Call][OptimizeOriginalGraphJudgeInsert] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, iter->first.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::OptimizeOriginalGraphForQuantize(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);
  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      ret = iter->second->OptimizeGraphPrepare(*compute_graph);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeGraphPrepare failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, iter->first.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Call][OptimizeGraphPrepare] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, iter->first.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::OptimizeGraphBeforeBuild(const ComputeGraphPtr &compute_graph) const {
  if (compute_graph == nullptr) {
    REPORT_INNER_ERROR("E19999", "Param compute_graph is nullptr, check invalid");
    GELOGE(GE_GRAPH_OPTIMIZE_COMPUTE_GRAPH_NULL, "[Check][Param] compute_graph is nullptr.");
    return GE_GRAPH_OPTIMIZE_COMPUTE_GRAPH_NULL;
  }

  EnginePlacer engine_place(compute_graph);
  Status ret = engine_place.Run();
  if (ret != SUCCESS) {
    REPORT_CALL_ERROR("E19999", "Assign atomic engine for graph %s failed", compute_graph->GetName().c_str());
    GELOGE(ret, "[Assign][Engine] Assign atomic engine for graph %s failed", compute_graph->GetName().c_str());
    return ret;
  }
  ret = engine_place.AssignCompositeEngine();
  if (ret != SUCCESS) {
    REPORT_CALL_ERROR("E19999", "Assign composite engine for graph %s failed", compute_graph->GetName().c_str());
    GELOGE(ret, "[Assign][Engine] Assign composite engine for graph %s failed", compute_graph->GetName().c_str());
    return ret;
  }

  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      ret = iter->second->OptimizeGraphBeforeBuild(*compute_graph);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeGraphBeforeBuild failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, iter->first.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Call][OptimizeGraphBeforeBuild] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, iter->first.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::OptimizeAfterStage1(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);
  GELOGD("OptimizeAfterStage1 in");
  if (GetContext().GetHostExecFlag()) {
    // graph exec on host, no need OptimizeAfterStage1
    return SUCCESS;
  }

  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto iter = graph_optimizer.begin(); iter != graph_optimizer.end(); ++iter) {
      GELOGI("Begin to optimize graph after stage1 by engine %s.", iter->first.c_str());
      ret = (iter->second)->OptimizeAfterStage1(*compute_graph);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeAfterStage1 failed, ret:%d, engine_name:%s, "
                           "graph_name:%s.", ret, iter->first.c_str(), compute_graph->GetName().c_str());
        GELOGE(ret, "[OptimizeAfterStage1]: graph optimize failed, ret:%d.", ret);
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::SetOptions(const ge::GraphManagerOptions &options) {
  if (options.framework_type >= static_cast<int32_t>(domi::FrameworkType::FRAMEWORK_RESERVED)) {
    REPORT_INPUT_ERROR("E10041", std::vector<std::string>({"parameter"}),
                       std::vector<std::string>({"options.framework_type"}));
    GELOGE(GE_GRAPH_OPTIONS_INVALID, "Optimize Type %d invalid.", options.framework_type);
    return GE_GRAPH_OPTIONS_INVALID;
  }
  optimize_type_ = static_cast<domi::FrameworkType>(options.framework_type);
  cal_config_ = options.calibration_conf_file;
  insert_op_config_ = options.insert_op_file;
  local_fmk_op_flag_ = options.local_fmk_op_flag;
  func_bin_path_ = options.func_bin_path;
  core_type_ = options.core_type;
  build_mode_ = options.build_mode;
  build_step_ = options.build_step;
  exclude_engines_ = options.exclude_engines;
  return SUCCESS;
}

bool GraphOptimize::IsExclude(const std::string &engine_name) const {
  return exclude_engines_.find(engine_name) != exclude_engines_.end();
}

void GraphOptimize::TranFrameOp(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL_JUST_RETURN(compute_graph);
  std::vector<std::string> local_framework_op_vec = {
    "TensorDataset", "QueueDataset", "DeviceQueueDataset", "ParallelMapDataset", "BatchDatasetV2",
    "IteratorV2",    "MakeIterator", "IteratorGetNext",    "FilterDataset",      "MapAndBatchDatasetV2"};
  for (auto &nodePtr : compute_graph->GetAllNodes()) {
    OpDescPtr op = nodePtr->GetOpDesc();
    GE_IF_BOOL_EXEC(op == nullptr, GELOGW("op is nullptr!"); continue);
    // fwkop black-white sheet
    std::vector<std::string>::iterator iter =
      std::find(local_framework_op_vec.begin(), local_framework_op_vec.end(), op->GetType());
    if (iter != local_framework_op_vec.end()) {
      // set - original_type
      if (!AttrUtils::SetStr(op, ATTR_NAME_FRAMEWORK_ORIGINAL_TYPE, op->GetType())) {
        GELOGW("TranFrameOp SetStr ATTR_NAME_FRAMEWORK_ORIGINAL_TYPE failed");
      }
      // set - framework_type
      // [No need to verify return value]
      ge::OpDescUtilsEx::SetType(op, "FrameworkOp");
      if (!AttrUtils::SetInt(op, ATTR_NAME_FRAMEWORK_FWK_TYPE, domi::FrameworkType::TENSORFLOW)) {
        GELOGW("TranFrameOp SetInt ATTR_NAME_FRAMEWORK_FWK_TYPE failed");
      }
    }
  }
}

Status GraphOptimize::IdentifyReference(const ComputeGraphPtr &compute_graph) const {
  for (auto &node : compute_graph->GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    auto op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    auto input_name_index = op_desc->GetAllInputName();
    bool is_ref = false;
    for (const auto &name_index : input_name_index) {
      const int32_t out_index = op_desc->GetOutputIndexByName(name_index.first);
      if (out_index != -1) {
        const auto &input_desc = op_desc->MutableInputDesc(name_index.second);
        if (input_desc == nullptr) {
          continue;
        }
        input_desc->SetRefPortByIndex({name_index.second});
        GELOGI("SetRefPort: set op[%s] input desc[%u-%s] ref.",
               op_desc->GetName().c_str(), name_index.second, name_index.first.c_str());
        auto output_desc = op_desc->GetOutputDesc(static_cast<uint32_t>(out_index));
        output_desc.SetRefPortByIndex({name_index.second});
        op_desc->UpdateOutputDesc(static_cast<uint32_t>(out_index), output_desc);
        GELOGI("SetRefPort: set op[%s] output desc[%u-%s] ref.",
               op_desc->GetName().c_str(), out_index, name_index.first.c_str());
        is_ref = true;
      }
    }
    if (is_ref) {
      AttrUtils::SetBool(op_desc, ATTR_NAME_REFERENCE, is_ref);
      GELOGI("param [node] %s is reference node, set attribute %s to be true.",
             node->GetName().c_str(), ATTR_NAME_REFERENCE.c_str());
    }
  }
  return SUCCESS;
}
Status GraphOptimize::OptimizeWholeGraph(const ComputeGraphPtr &compute_graph) const {
  GE_CHECK_NOTNULL(compute_graph);
  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret == SUCCESS) {
    for (auto &iter : graph_optimizer) {
      GELOGI("Begin to optimize whole graph by engine %s", iter.first.c_str());
      ret = iter.second->OptimizeWholeGraph(*compute_graph);
      GE_DUMP(compute_graph, "OptimizeWholeGraph" + iter.first);
      if (ret != SUCCESS) {
        REPORT_INNER_ERROR("E19999", "Call OptimizeWholeGraph failed, ret:%d, engine_name:%s, "
                           "graph_name:%s", ret, iter.first.c_str(),
                           compute_graph->GetName().c_str());
        GELOGE(ret, "[Call][OptimizeWholeGraph] failed, ret:%d, engine_name:%s, graph_name:%s",
               ret, iter.first.c_str(), compute_graph->GetName().c_str());
        return ret;
      }
    }
  }
  return ret;
}

Status GraphOptimize::OptimizeSubgraphProc(ComputeGraph &graph, const bool is_pre) const {
  std::vector<std::pair<std::string, GraphOptimizerPtr>> graph_optimizer;
  Status ret = GetValidGraphOptimizer(graph_optimizer);
  if (ret != SUCCESS) {
    return ret;
  }

  const std::string proc_str = (is_pre ? "pre" : "post");
  for (auto &iter : graph_optimizer) {
    GELOGI("Begin subgraph %s proc by engine %s", proc_str.c_str(), iter.first.c_str());
    if (is_pre) {
      ret = iter.second->OptimizeSubgraphPreProc(graph);
    } else {
      ret = iter.second->OptimizeSubgraphPostProc(graph);
    }
    GE_ASSERT_SUCCESS(ret, "Subgraph %s proc failed, ret:%d, engine_name:%s, graph_name:%s",
                      proc_str.c_str(), ret, iter.first.c_str(), graph.GetName().c_str());
  }
  return ret;
}

Status GraphOptimize::OptimizeSubgraphPreProc(ComputeGraph &graph) const {
  return OptimizeSubgraphProc(graph, true);
}

Status GraphOptimize::OptimizeSubgraphPostProc(ComputeGraph &graph) const {
  return OptimizeSubgraphProc(graph, false);
}

namespace {
void FreeModelData(ge::ModelData *model) {
  if (model == nullptr || model->model_data == nullptr || model->model_len == 0U) {
    return;
  }
  delete[] static_cast<char *>(model->model_data);
  delete model;
}

ge::Status GetRootModelFromOmFile(const char *path, ge::GeRootModelPtr &model) {
  std::unique_ptr<ge::ModelData, decltype(&FreeModelData)> model_data(new (std::nothrow) ge::ModelData(),
                                                                      FreeModelData);
  GE_ASSERT_NOTNULL(model_data, "Failed create model data buffer");
  GE_ASSERT_SUCCESS(ge::ModelParserBase::LoadFromFile(path, -1, *model_data), "Failed load model data from file %s",
                    path);
  ge::ModelHelper model_helper;
  GE_ASSERT_SUCCESS(model_helper.LoadRootModel(*model_data), "Failed load root model from model data of %s", path);
  model = model_helper.GetGeRootModel();
  GE_ASSERT_NOTNULL(model, "Root model of om %s is nullptr", path);
  return ge::SUCCESS;
}

Status UpdateNodeName(const NodePtr& node, const std::string &name) {
  std::string old_name = node->GetName();
  node->GetOpDesc()->SetName(name);
  const static std::vector<std::pair<std::string, std::string>> kRelatedAttrRules = {{"", "_kernelname"},
                                                                                     {"", "_atomic_kernelname"}};
  for (auto &rule : kRelatedAttrRules) {
    std::string v;
    std::string old_attr_name = rule.first + old_name + rule.second;
    std::string attr_name = rule.first + name + rule.second;
    if (AttrUtils::GetStr(node->GetOpDesc(), old_attr_name, v)) {
      GELOGI("Set node %s attr %s to %s", node->GetName().c_str(), attr_name.c_str(), v.c_str());
      GE_ASSERT(AttrUtils::SetStr(node->GetOpDesc(), attr_name, v), "Failed set attr %s", attr_name.c_str());
    } else {
      GELOGW("Node %s does not has attr %s", old_name.c_str(), old_attr_name.c_str());
    }
  }
  return ge::SUCCESS;
}

Status UpdateSubgraphName(const NodePtr& om_node, const ComputeGraphPtr& root) {
  auto subgraphs = root->GetAllSubgraphs();
  std::map<std::string, std::string> subgraph_new_names;
  for (const auto &graph : subgraphs) {
    auto iter = subgraph_new_names.emplace(graph->GetName(), om_node->GetName() + "_" + graph->GetName());
    GELOGI("Subgraph %s will change name to %s", graph->GetName().c_str(), iter.first->second.c_str());
  }
  for (auto &node : root->GetAllNodes()) {
    size_t idx = 0U;
    GELOGI("Start update subgraph instance name for node %s", node->GetName().c_str());
    for (auto &name : node->GetOpDesc()->GetSubgraphInstanceNames()) {
      GELOGI("Update node %s subgraph %zu instance name from %s to %s", node->GetName().c_str(), idx, name.c_str(),
             subgraph_new_names[name].c_str());
      node->GetOpDesc()->SetSubgraphInstanceName(idx++, subgraph_new_names[name]);
    }
  }
  for (const auto &graph : subgraphs) {
    // Remove and re-add subgraph for correct name:subgraph map
    GELOGI("Remove subgraph %s of %s", graph->GetName().c_str(), root->GetName().c_str());
    root->RemoveSubgraph(graph->GetName());
    graph->SetName(subgraph_new_names[graph->GetName()]);
    GELOGI("Add subgraph %s to %s", graph->GetName().c_str(), root->GetName().c_str());
    GE_ASSERT_NOTNULL(root->AddSubGraph(graph));
  }
  return ge::SUCCESS;
}

using PreCompiledInfo = std::map<ge::NodePtr, GeRootModelPtr>;
ge::Status CollectPrecompiledNode(ge::ComputeGraphPtr &compute_graph, PreCompiledInfo &precompiled_info) {
  for (auto &node : compute_graph->GetAllNodes()) {
    std::string om_file;
    if (!ge::AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_OM_BINARY_PATH, om_file) || om_file.empty()) {
      continue;
    }
    GELOGI("Collect precompiled node %s with om %s", node->GetName().c_str(), om_file.c_str());
    auto &model = precompiled_info[node];
    GE_ASSERT_SUCCESS(GetRootModelFromOmFile(om_file.c_str(), model), "Failed load graph from file %s",
                      om_file.c_str());
  }
  return ge::SUCCESS;
}

ge::Status GetIrInputNameAndTypes(const NodePtr &node, std::vector<std::pair<std::string, IrInputType>> &result) {
  auto op = ge::OperatorFactory::CreateOperator("temp", node->GetType().c_str());
  op.BreakConnect();
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  GE_ASSERT_NOTNULL(op_desc, "Failed create operator for recover ir_def of %s", node->GetType().c_str());
  result = op_desc->GetIrInputs();
  return SUCCESS;
}

ge::Status UpdateOmGraphIOParentIndex(const NodePtr &om_node, const ge::ComputeGraphPtr &graph) {
  std::vector<std::pair<std::string, IrInputType>> ir_inputs;
  GE_ASSERT_SUCCESS(GetIrInputNameAndTypes(om_node, ir_inputs));
  GE_ASSERT(std::all_of(ir_inputs.begin(), ir_inputs.end(), [&om_node](std::pair<std::string, IrInputType> item) {
    if (item.second == IrInputType::kIrInputDynamic) {
      GELOGE(FAILED, "Unsupported dynamic input %s of op %s", item.first.c_str(), om_node->GetType().c_str());
    }
    return item.second != IrInputType::kIrInputDynamic;
  }));

  std::map<uint32_t, NodePtr> index_to_data_node;
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      uint32_t index = 0U;
      GE_ASSERT(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index));
      index_to_data_node[index] = node;
    } else if (node->GetType() == NETOUTPUT) {
      auto num_inputs = node->GetAllInDataAnchorsSize();
      for (uint32_t index = 0U; index < num_inputs; index++) {
        auto desc = node->GetOpDesc()->MutableInputDesc(index);
        GE_ASSERT_NOTNULL(desc, "Input desc %u of node %s is nullptr", index, node->GetName().c_str());
        GE_ASSERT(AttrUtils::SetInt(*desc, ATTR_NAME_PARENT_NODE_INDEX, index));
      }
    }
  }
  // Handle op without optional input match om-with-optional
  bool is_om_with_optional_input = false;
  if (index_to_data_node.size() != om_node->GetAllInDataAnchorsSize()) {
    GE_ASSERT_EQ(ir_inputs.size(), index_to_data_node.size());
    is_om_with_optional_input = true;
  }
  // Data index of om-graph must be continuous
  GE_ASSERT_EQ(index_to_data_node.rbegin()->first + 1U, index_to_data_node.size());
  uint32_t parent_index = 0U;
  uint32_t unfed_num = 0U;
  for (auto &item : index_to_data_node) {
    auto &ir_input_name_and_type = ir_inputs[item.first];
    if (is_om_with_optional_input && (ir_input_name_and_type.second == IrInputType::kIrInputOptional) &&
        om_node->GetOpDesc()->GetValidInputNameByIndex(item.first - unfed_num) != ir_input_name_and_type.first) {
      GELOGI("Replace unfed input %s of node %s", ir_input_name_and_type.first.c_str(), om_node->GetName().c_str());
      auto op_desc = item.second->GetOpDesc();
      ge::OpDescUtilsEx::SetType(op_desc, "UnfedData");
      unfed_num++;
      continue;
    }
    GE_ASSERT(AttrUtils::SetInt(item.second->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, parent_index++));
  }
  return ge::SUCCESS;
}

ge::Status GetOutNodeAndAnchor(const ge::NodePtr &node, size_t index,
                               std::pair<NodePtr, InDataAnchorPtr> &node_and_anchor) {
  auto node_and_anchors = node->GetOutDataNodesAndAnchors();
  GE_ASSERT(index < node_and_anchors.size());
  node_and_anchor = node_and_anchors.at(index);
  return ge::SUCCESS;
}

ge::Status GetIndexedDataNodes(const ge::ComputeGraphPtr &graph, std::map<uint32_t, NodePtr> &index_to_data_node) {
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() != DATA) {
      continue;
    }
    uint32_t index = 0U;
    GE_ASSERT(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index));
    index_to_data_node[index] = node;
  }
  return ge::SUCCESS;
}

ge::Status UpdateOpTilingTargetNodeName(const std::vector<NodePtr> &op_tiling_nodes, const ge::ComputeGraphPtr &graph) {
  for (auto &node : op_tiling_nodes) {
    std::string tiling_node;
    if (AttrUtils::GetStr(node->GetOpDesc(), "tiling_node", tiling_node) && (!tiling_node.empty())) {
      std::string new_tiling_node = graph->GetName() + "/" + tiling_node;
      GELOGI("Update OpTiling node %s tiling node to %s", node->GetName().c_str(), new_tiling_node.c_str());
      GE_ASSERT(AttrUtils::SetStr(node->GetOpDesc(), "tiling_node", new_tiling_node),
                "Failed set tiling_node on node %s", node->GetName().c_str());
    } else {
      GELOGI("Start find target for OpTiling node %s", node->GetName().c_str());
      std::pair<NodePtr, InDataAnchorPtr> node_and_anchor;
      GE_ASSERT_SUCCESS(GetOutNodeAndAnchor(node, 1U, node_and_anchor));
      while (node_and_anchor.first->GetType() == IDENTITY || node_and_anchor.first->GetType() == IF ||
             node_and_anchor.first->GetType() == DATA) {
        GELOGI("Find OpTiling target reach %s:%s", node_and_anchor.first->GetName().c_str(),
               node_and_anchor.first->GetType().c_str());
        if (node_and_anchor.first->GetType() == IDENTITY) {
          GE_ASSERT_SUCCESS(GetOutNodeAndAnchor(node_and_anchor.first, 0U, node_and_anchor));
          continue;
        }
        if (node_and_anchor.first->GetType() == IF) {
          auto sub_graph = ge::GraphUtils::FindRootGraph(graph)->GetSubgraph(
              node_and_anchor.first->GetOpDesc()->GetSubgraphInstanceName(0));
          std::map<uint32_t, NodePtr> index_to_data_node;
          GE_ASSERT_SUCCESS(GetIndexedDataNodes(sub_graph, index_to_data_node));
          GE_ASSERT(node_and_anchor.second->GetIdx() >= 1);
          auto iter = index_to_data_node.find(node_and_anchor.second->GetIdx() - 1U);
          GE_ASSERT(iter != index_to_data_node.end());
          node_and_anchor.first = iter->second;
          continue;
        }
        auto out_control_nodes = node_and_anchor.first->GetOutControlNodes();
        if (!out_control_nodes.empty()) {
          node_and_anchor.first = *out_control_nodes.begin();
          break;
        } else {
          GE_ASSERT_SUCCESS(GetOutNodeAndAnchor(node_and_anchor.first, 0U, node_and_anchor));
          continue;
        }
      }
      GELOGI("Found target %s for OpTiling node %s", node_and_anchor.first->GetName().c_str(), node->GetName().c_str());
      GE_ASSERT(AttrUtils::SetStr(node->GetOpDesc(), "tiling_node", node_and_anchor.first->GetName()));
    }
  }
  return ge::SUCCESS;
}

ge::Status UpdateOmGraphNodeName(const ge::ComputeGraphPtr &graph) {
  std::vector<NodePtr> op_tiling_nodes;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetType() == "OpTiling") {
      op_tiling_nodes.emplace_back(node);
    }
    GE_ASSERT_SUCCESS(UpdateNodeName(node, graph->GetName() + "/" + node->GetName()),
                      "Failed update name for node %s", node->GetName().c_str());
  }
  GE_ASSERT_SUCCESS(UpdateOpTilingTargetNodeName(op_tiling_nodes, graph));
  return ge::SUCCESS;
}

ge::Status BuildFunctionOpDescForOmNode(const ge::NodePtr &om_node, ge::OpDescPtr &pcall) {
  pcall = MakeShared<ge::OpDesc>("PartitionedCall_" + om_node->GetName(), "PartitionedCall");
  GE_ASSERT_NOTNULL(pcall, "Failed create partition op");
  int32_t idx = 0;
  for (auto &desc : om_node->GetOpDesc()->GetAllInputsDescPtr()) {
    GE_ASSERT_GRAPH_SUCCESS(pcall->AddInputDesc("args" + std::to_string(idx++), *desc));
  }
  idx = 0;
  for (auto &desc : om_node->GetOpDesc()->GetAllOutputsDescPtr()) {
    GE_ASSERT_GRAPH_SUCCESS(pcall->AddOutputDesc("output" + std::to_string(idx++), *desc));
  }
  GE_ASSERT(pcall->SetExtAttr("_binary_origin_node", om_node));
  return ge::SUCCESS;
}

ge::Status ReplaceNodeByDesc(const ge::NodePtr &om_node, const ge::OpDescPtr &pcall, ge::NodePtr &node) {
  auto owner_graph = om_node->GetOwnerComputeGraph();
  node = owner_graph->InsertNode(om_node, pcall);
  GE_ASSERT_NOTNULL(node, "Failed create partition node");

  int32_t idx = 0;
  for (auto &node_and_anchor : om_node->GetInDataNodesAndAnchors()) {
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(node_and_anchor.second, node->GetInDataAnchor(idx++)));
  }
  for (auto &ctrl_in : om_node->GetInControlNodes()) {
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(ctrl_in->GetOutControlAnchor(), node->GetInControlAnchor()));
  }

  idx = 0;
  for (auto &node_and_anchor : om_node->GetOutDataNodesAndAnchors()) {
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(node_and_anchor.second->GetPeerOutAnchor(), node_and_anchor.second));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(node->GetOutDataAnchor(idx++), node_and_anchor.second));
  }
  for (auto &ctrl_out : om_node->GetOutControlNodes()) {
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(node->GetOutControlAnchor(), ctrl_out->GetInControlAnchor()));
  }
  GELOGI("Remove node %s on graph %s", om_node->GetName().c_str(), owner_graph->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(owner_graph->RemoveNode(om_node), "Failed remove node %s", om_node->GetName().c_str());

  return ge::SUCCESS;
}
}

ge::Status GraphOptimize::ReplacePrecompiledNodeWithOmGraph(ge::ComputeGraphPtr &compute_graph) const {
  GELOGI("Try replace om node of graph %s with om graph", compute_graph->GetName().c_str());
  PreCompiledInfo precompiled_info;
  GE_ASSERT_SUCCESS(CollectPrecompiledNode(compute_graph, precompiled_info));
  GELOGI("Graph %s has %zu precompiled nodes", compute_graph->GetName().c_str(), precompiled_info.size());
  for (auto &item : precompiled_info) {
    auto &om_node = item.first;
    auto &root_model = item.second;
    auto &subgraph = root_model->GetRootGraph();
    GE_DUMP(subgraph, "OM_" + subgraph->GetName());
    subgraph->SetName(om_node->GetName() + "_" + subgraph->GetName());
    GELOGI("Replace precompiled node %s with subgraph %s", om_node->GetName().c_str(), subgraph->GetName().c_str());
    GE_ASSERT_SUCCESS(UpdateOmGraphIOParentIndex(om_node, subgraph));
    GE_ASSERT_SUCCESS(UpdateOmGraphNodeName(subgraph));

    ge::OpDescPtr pcall = nullptr;
    GE_ASSERT_GRAPH_SUCCESS(BuildFunctionOpDescForOmNode(om_node, pcall));

    GE_ASSERT_GRAPH_SUCCESS(pcall->AddSubgraphName("f"));
    GE_ASSERT_GRAPH_SUCCESS(pcall->SetSubgraphInstanceName(0, subgraph->GetName()));
    GE_ASSERT(AttrUtils::SetBool(pcall, ATTR_NAME_IS_UNKNOWN_SHAPE, subgraph->GetGraphUnknownFlag()));

    auto owner_graph = om_node->GetOwnerComputeGraph();
    GE_ASSERT_SUCCESS(UpdateSubgraphName(om_node, subgraph));

    // Call engine api for rebuild online compile result
    auto &subgraph_models = root_model->GetSubgraphInstanceNameToModel();
    std::vector<const TBEKernelStore*> tbe_kernels;
    std::vector<const CustAICPUKernelStore*> aicpu_kernels;
    for (auto &graph_model : subgraph_models) {
      GE_ASSERT_NOTNULL(graph_model.second, "Compiled model of graph %s is nullptr", graph_model.first.c_str());
      tbe_kernels.emplace_back(&graph_model.second->GetTBEKernelStore());
      aicpu_kernels.emplace_back(&graph_model.second->GetCustAICPUKernelStore());
    }
    auto lookup = [&tbe_kernels](const std::string &kernel_name) -> ge::OpKernelBinPtr {
      for (auto kernel_store : tbe_kernels) {
        auto kernel = kernel_store->FindKernel(kernel_name);
        if (kernel != nullptr) {
          return kernel;
        }
      }
      return nullptr;
    };
    subgraph->SetParentNode(om_node); // Temporary reguard om node as parent

    for (auto &typed_optimizer : OpsKernelManager::GetInstance().GetAllGraphOptimizerObjs()) {
      GELOGI("Optimize subgraph %s of precompiled op by %s", subgraph->GetName().c_str(),
             typed_optimizer.first.c_str());
      auto &engine_optimizer = typed_optimizer.second;
      GE_ASSERT_SUCCESS(engine_optimizer->OptimizeSubgraphOfPrecompiledOp(*subgraph, lookup));
    }

    ge::NodePtr node = nullptr;
    GE_ASSERT_SUCCESS(ReplaceNodeByDesc(om_node, pcall, node), "Failed replace om node %s", om_node->GetName().c_str());
    subgraph->SetParentNode(node);
    subgraph->SetParentGraph(owner_graph);
    auto root_graph = GraphUtils::FindRootGraph(owner_graph);
    GELOGI("Add subgraph %s of node %s on %s to root graph %s", subgraph->GetName().c_str(), node->GetName().c_str(),
           owner_graph->GetName().c_str(), root_graph->GetName().c_str());
    GE_ASSERT_NOTNULL(root_graph->AddSubGraph(subgraph));
    auto om_subgraphs = subgraph->GetAllSubgraphs();
    for (const auto &graph : om_subgraphs) {
      GELOGI("Move subgraph %s of node %s to root graph %s", graph->GetName().c_str(),
             graph->GetParentNode()->GetName().c_str(), root_graph->GetName().c_str());
      GE_ASSERT_NOTNULL(root_graph->AddSubGraph(graph));
    }
  }
  return SUCCESS;
}
}  // namespace ge
