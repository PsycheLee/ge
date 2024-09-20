/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fftsplus_graph_optimizer.h"
#include "fftsplus_graph_rescope.h"
#include <memory>
#include <mutex>
#include <vector>
#include <unordered_set>
#include <nlohmann/json.hpp>
#include "optimizer/cache_optimizer/cache_manager.h"
#include "inc/ffts_utils.h"
#include "engine/engine_manager.h"
#include "ge/ge_api_types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/ge_context.h"
#include "graph/tuning_utils.h"
#include "inc/ffts_configuration.h"
#include "common/aicore_util_attr_define.h"
#include "common/aicore_util_constants.h"
#include "common/thread_slice_info_utils.h"
#include "common/configuration.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"

namespace ffts {
const std::string kMemoryPriority = "MemoryPriority";
const int64_t kSizeAlignedLimit = 32;
thread_local bool FFTSPlusGraphOptimizer::sta_in_dy_flag_ = false;

void FFTSPlusGraphOptimizer::JudgeThreadTensorAlignedAndAlarm(ge::NodePtr &node,
                                                              vector<vector<vector<DimRange>>> &tensor_slice,
                                                              const bool &is_input) const {
  if (node == nullptr) {
    return;
  }
  for (size_t i = 0; i < tensor_slice.size(); i++) {
    for (size_t j = 0; j < tensor_slice[i].size(); j++) {
      const auto &tensor_desc = is_input ? node->GetOpDesc()->MutableInputDesc(j) :
                                node->GetOpDesc()->MutableOutputDesc(j);
      if (!tensor_desc) {
        continue;
      }
      ge::DataType tensor_type = tensor_desc->GetDataType();
      auto data_size = ge::GetSizeByDataType(tensor_type);
      int64_t size = data_size;
      for (size_t k = 0; k < tensor_slice[i][j].size(); k++) {
        size *= (tensor_slice[i][j][k].higher - tensor_slice[i][j][k].lower);
      }

      if (size % kSizeAlignedLimit != 0) {
        FFTS_LOGW("slice op: %s,%s is not 32 aligned, %zu-%zu, %s", node->GetOpDesc()->GetName().c_str(),
                  node->GetOpDesc()->GetType().c_str(), i, j, is_input ? "input" : "output");
      }
    }
  }
}

void FFTSPlusGraphOptimizer::GetSliceInfo(ge::ComputeGraph &graph) const {
  for (auto &node : graph.GetDirectNode()) {
    FFTS_CHECK(node == nullptr, FFTS_LOGW("node is nullptr"), return);
    ThreadSliceMapPtr slice_info_ptr = GetSliceInfoFromJson(node->GetOpDesc());
    if (slice_info_ptr != nullptr) {
      (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr);
      FFTS_LOGD("GetSliceInfo: %u of op: %s success, thread_id:%u, slice_instance_num:%u, original_node:%s.",
                slice_info_ptr->thread_scope_id, node->GetOpDesc()->GetName().c_str(), slice_info_ptr->thread_id,
                slice_info_ptr->slice_instance_num, slice_info_ptr->original_node.c_str());
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, slice_info_ptr->thread_scope_id);
      (void)ge::AttrUtils::SetBool(node->GetOpDesc(), kTypeFFTSPlus, true);
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kThreadMode, slice_info_ptr->thread_mode);
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kThreadId, slice_info_ptr->thread_id);
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kSliceInstanceNum, slice_info_ptr->slice_instance_num);
      (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kOriginalNode, slice_info_ptr->original_node);
      (void)JudgeThreadTensorAlignedAndAlarm(node, slice_info_ptr->input_tensor_slice, true);
      (void)JudgeThreadTensorAlignedAndAlarm(node, slice_info_ptr->output_tensor_slice, false);
    }
  }
}

ThreadSliceMapPtr FFTSPlusGraphOptimizer::GetSliceInfoFromJson(const ge::OpDescPtr &op_desc_ptr) const {
  std::string str_slice_info;
  ThreadSliceMapPtr slice_info_ptr = nullptr;

  (void)ge::AttrUtils::GetStr(op_desc_ptr, kAttrSgtJsonInfo, str_slice_info);
  FFTS_LOGD("Get op: %s Slice info: %s success.", op_desc_ptr->GetName().c_str(), str_slice_info.c_str());
  if (str_slice_info.empty()) {
    FFTS_LOGW("Node:%s, slice info is empty.", op_desc_ptr->GetName().c_str());
  } else {
    try {
      nlohmann::json slice_info_json = nlohmann::json::parse(str_slice_info);
      if (slice_info_json.is_null()) {
        FFTS_LOGW("Get l2 info: %s is empty.", str_slice_info.c_str());
      } else {
        FFTS_MAKE_SHARED(slice_info_ptr = std::make_shared<ThreadSliceMap>(), return nullptr);
        slice_info_json.get_to(*slice_info_ptr);
      }
    } catch (const nlohmann::json::exception &e) {
      FFTS_LOGE("Parse json str failed, %s", e.what());
      return nullptr;
    }
  }
  return slice_info_ptr;
}

FFTSPlusGraphOptimizer::FFTSPlusGraphOptimizer()
    : graph_optimizer_attr_({kFFTSPlusCoreName, ge::ENGINE}),
      init_flag_(false) {}

FFTSPlusGraphOptimizer::~FFTSPlusGraphOptimizer() {}


Status FFTSPlusGraphOptimizer::Initialize(const std::map<std::string, std::string>& options,
                                          ge::OptimizeUtility *const optimize_utility) {
  (void)options;
  (void)optimize_utility;
  FFTS_LOGI("Begin to init FFTSPlusGraphOptimizer.");
  // if graph optimizer has been initialized, return success
  if (GetPlatformFFTSMode() != FFTSMode::FFTS_MODE_FFTS_PLUS) {
    FFTS_LOGW("FFTSPlusGraphOptimizer ffts_plus flag is 0");
    return SUCCESS;
  }
  if (init_flag_) {
    FFTS_LOGW("FFTSPlusGraphOptimizer has been initialized.");
    return SUCCESS;
  }
  FFTS_MAKE_SHARED(ffts_lock_ptr_ = std::make_shared<std::mutex>(), return FAILED);
  Status ret = InitLibPath();
  if (ret != SUCCESS) {
    FFTS_LOGW("Failed to get the so path.");
    return FAILED;
  }
  const string FFTS_OPTIMIZER_FUNC_NAME = "FFTSOptimize";
  const std::string LX_FUSION_PLUGIN = "libgraph_tuner.so";
  const string WINDOWS_SIZE_OPTIMIZE_FUNC_NAME = "WindowSizeOptimize";
  string plugin_path = lib_path_ + LX_FUSION_PLUGIN;
  FFTS_MAKE_SHARED(lx_fusion_plugin_ffts_plus_ = std::make_shared<PluginManager>(plugin_path), return FAILED);
  FFTS_CHECK(lx_fusion_plugin_ffts_plus_ == nullptr, REPORT_FFTS_ERROR("[GraphOpt][Init][InitLxFusPlg] Create lx \
             fusion plugin manager ptr failed."),
  return FAILED);
  if (lx_fusion_plugin_ffts_plus_->OpenPlugin(plugin_path) != SUCCESS) {
    FFTS_LOGE("Failed to open %s.", plugin_path.c_str());
    return FAILED;
  }
  ret = lx_fusion_plugin_ffts_plus_->GetFunction<tune::Status, ge::ComputeGraph &, std::string &, bool, uint32_t &>(
      FFTS_OPTIMIZER_FUNC_NAME, FFTSOptimizer_);
  if (ret != SUCCESS) {
    FFTS_LOGW("Failed to get the function %s in the plugin %s.", FFTS_OPTIMIZER_FUNC_NAME.c_str(), plugin_path.c_str());
    (void)lx_fusion_plugin_ffts_plus_->CloseHandle();
    return FAILED;
  }
  ret = lx_fusion_plugin_ffts_plus_->GetFunction<tune::Status, const ge::ComputeGraph &>(
      WINDOWS_SIZE_OPTIMIZE_FUNC_NAME, window_size_optimize_);
  if (ret != SUCCESS) {
    FFTS_LOGW("Failed to get the WindowSizeOptimize in the sgt plugin");
    (void)lx_fusion_plugin_ffts_plus_->CloseHandle();
    return FAILED;
  }
  init_flag_ = true;
  FFTS_LOGI("Initialize success.");
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::Finalize() {
  if (!init_flag_) {
    FFTS_LOGW("FFTSPlusGraphOptimizer finalize is not allowed, initialize first is necessary.");
    return SUCCESS;
  }
  FFTS_CHECK_NOTNULL(lx_fusion_plugin_ffts_plus_);
  (void)lx_fusion_plugin_ffts_plus_->CloseHandle();
  init_flag_ = false;
  FFTS_LOGD("Finalized success.");
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::ConvertPartitionCalledOp(ge::ComputeGraph& graph) {
  std::shared_ptr<fe::GraphComm> graph_comm_ptr = nullptr;
  FFTS_MAKE_SHARED(graph_comm_ptr = std::make_shared<fe::GraphComm>(fe::AI_CORE_NAME, ffts_lock_ptr_), return FAILED);
  FFTS_CHECK(graph_comm_ptr == nullptr, FFTS_LOGE("graphCommPtr is nullptr."), return FAILED);
  if (graph_comm_ptr->ConvertFixpipePartitionCalledOp(graph, fe::FFTS_MODE_FFTS_PLUS) != SUCCESS) {
    REPORT_FFTS_ERROR("[OptimizeFusedGraph][ConvertPartitionCalledOp] trans fixpipe to func op failed, grpah [%s].",
                      graph.GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::UnfoldPartitionCalledOp(ge::ComputeGraph& graph) {
  std::shared_ptr<fe::GraphComm> graph_comm_ptr = nullptr;
  FFTS_MAKE_SHARED(graph_comm_ptr = std::make_shared<fe::GraphComm>(fe::AI_CORE_NAME, ffts_lock_ptr_), return FAILED);
  FFTS_CHECK(graph_comm_ptr == nullptr, FFTS_LOGE("graphCommPtr is nullptr."), return FAILED);
  FFTS_CHECK(graph_comm_ptr->UnfoldFuncOp(graph) != SUCCESS,
             REPORT_FFTS_ERROR("[OptimizeFusedGraph][UnfoldFuncOp] unfold func op failed, grpah [%s].",
                               graph.GetName().c_str()), return FAILED);
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::OptimizeOriginalGraph(ge::ComputeGraph& graph) {
  if (!init_flag_) {
    REPORT_FFTS_ERROR("[GraphOpt][init] FEGraphOptimizer has not been initialized.");
    return FAILED;
  }
  auto ffts_ini_content = Configuration::Instance().GetFftsOptimizeEnable();
  if (ffts_ini_content == kFftsFlagAllSubgraph || ffts_ini_content == kFftsFlagDefault) {
    ge::AttrUtils::SetBool(graph, kFftsSwitch, true);
  }
  DumpGraphAndOnnx(graph, "OptimizeOriginalGraph_FeTopoSortingAfter");
  DumpSubGraphAndOnnx(graph, "OptimizeOriginalGraph_FeTopoSortingAfter_Subgraph");

  FFTS_LOGI("Optimize original graph[%s] success, node_size:%zu.", graph.GetName().c_str(), graph.GetAllNodesSize());
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::OptimizeFusedGraph(ge::ComputeGraph& graph) {
  FFTS_LOGD("Begin to optimizing fused graph in engine[%s].", graph_optimizer_attr_.engineName.c_str());
  if (!init_flag_) {
    FFTS_LOGW("OptimizeFusedGraph is not allowed, initialize firstly.");
    return FAILED;
  }

  if (fe::Configuration::Instance(fe::AI_CORE_NAME).IsEnableVirtualType()) {
    FFTS_LOGI("Not allow to enable ffts plus when enable virtual type.");
    return SUCCESS;
  }

  FFTS_TIMECOST_START(OptimizeFusedGraph);

  if (UnfoldPartitionCalledOp(graph) != SUCCESS) {
    return FAILED;
  }

  for (const auto &node : graph.GetDirectNode()) {
    if (kWeightTypes.count(node->GetType()) > 0 && node->GetInDataNodes().empty()) {
      (void)ge::AttrUtils::SetBool(node->GetOpDesc(), ge::ATTR_NAME_IS_FFTS_UNSUPPORTED, true);
    }
  }

  // do sgt slice
  FFTS_CHECK(FFTSOptimizer_ == nullptr, REPORT_FFTS_ERROR("[SubGraphOpt][BufFusProc] FFTSOptimizerFunc is nullptr."),
  return FAILED);
  FFTS_TIMECOST_START(SgtSlice);
  auto ffts_ini_content = Configuration::Instance().GetFftsOptimizeEnable();
  uint32_t ffts_flag = 0U;
  if (FFTSOptimizer_(graph, ffts_ini_content, true, ffts_flag) != tune::SUCCESS) {
    REPORT_FFTS_ERROR("[SubGraphOpt][BufFusProc][fuc] FFTSOptimizerFunc failed. ffts_ini_content:%s flag:%u",
                      ffts_ini_content.c_str(), ffts_flag);
    return FAILED;
  }
  FFTS_TIMECOST_END_LOGI(SgtSlice, "FFTSPlusGraphOptimizer::OptimizeFusedGraph.SgtSlice");
  GetSliceInfo(graph);
  const auto &parent_node = graph.GetParentNode();
  bool is_control_graph =
       (parent_node != nullptr && (CONTROL_OP_V2_TYPE.find(parent_node->GetType()) != CONTROL_OP_V2_TYPE.end()));
  if (is_control_graph) {
    FFTS_LOGD("graph %s 's parent node is control Op %s, skipped gen FunctionOp.",
              graph.GetName().c_str(), parent_node->GetName().c_str());
  }
  if (ConvertPartitionCalledOp(graph) != SUCCESS) {
    return FAILED;
  }
  FFTS_TIMECOST_START(TransSubGraphToFunctionOp);
  if (TransSubGraphToFunctionOp(graph) != SUCCESS) {
    FFTS_LOGE("TransSubGraphToFunctionOp failed, graph %s.", graph.GetName().c_str());
    return FAILED;
  }
  FFTS_TIMECOST_END_LOGI(TransSubGraphToFunctionOp,
                         "FFTSPlusGraphOptimizer::OptimizeFusedGraph.TransSubGraphToFunctionOp");

  /* makeup some adjoined single ops -> ffts+ subgraph  */
  if (ffts_ini_content == kFftsFlagAllSubgraph && MakeupSingleopsToFunctionOp(graph) != SUCCESS) {
    FFTS_LOGW("MakeupSingleopsToFunctionOp failed, graph %s.", graph.GetName().c_str());
    return SUCCESS;
  }

  FFTS_TIMECOST_END(OptimizeFusedGraph, "FFTSPlusGraphOptimizer::OptimizeFusedGraph");
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::GetAttributes(ge::GraphOptimizerAttribute& attrs) const {
  attrs = graph_optimizer_attr_;
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::OptimizeWholeGraph(ge::ComputeGraph& graph) {
  (void)graph;
  return SUCCESS;
}

ge::OpDescPtr FFTSPlusGraphOptimizer::CreateFunctionOp(vector<ge::NodePtr> &node_vec) const {
  if (node_vec.empty()) {
    return nullptr;
  }
  ge::NodePtr first_node = node_vec[0];
  FFTS_CHECK(first_node == nullptr, FFTS_LOGE("CreateFusionOp nullptr Pointer."), return nullptr);
  ge::OpDescPtr function_opdef = nullptr;
  FFTS_MAKE_SHARED(function_opdef = std::make_shared<ge::OpDesc>(ge::OpDesc()), return nullptr);
  std::string fusion_node_name;

  for (ge::NodePtr &node : node_vec) {
    FFTS_CHECK(node == nullptr, REPORT_FFTS_ERROR("[FFTSSubGraphOpt][CrtFuncOp] node is nullptr."), return nullptr);
    fusion_node_name += node->GetOpDesc()->GetName();
      if (fusion_node_name.size() > kMaxOpNmaLen) {
      fusion_node_name = first_node->GetOpDesc()->GetName() + "_ffts_fusion";
      break;
    }
  }
  function_opdef->SetName(fusion_node_name);
  ge::OpDescUtilsEx::SetType(function_opdef, PARTITIONEDCALL);

  // copy session graph id
  string session_graph_id;
  if (ge::AttrUtils::GetStr(first_node->GetOpDesc(), ge::ATTR_NAME_SESSION_GRAPH_ID, session_graph_id)) {
    if (!ge::AttrUtils::SetStr(function_opdef, ge::ATTR_NAME_SESSION_GRAPH_ID, session_graph_id)) {
      FFTS_LOGE("Op[%s]: fail to set the attribute %s.", fusion_node_name.c_str(),
                ge::ATTR_NAME_SESSION_GRAPH_ID.c_str());
      return nullptr;
    }
  }

  return function_opdef;
}

static void SetReuseInputAttr(ge::OpDescPtr &function_op_desc)
{
  for (size_t i = 0; i < function_op_desc->GetAllOutputsDescSize(); i++) {
    auto out_desc = function_op_desc->MutableOutputDesc(i);
    if (out_desc == nullptr) {
      continue;
    }
    ge::TensorUtils::SetReuseInput(*out_desc.get(), false);
  }
}

static Status UpdateNodeInputAxis(ge::NodePtr node, ffts::ThreadSliceMapPtr slice_info_ptr)
{
  if (slice_info_ptr->input_tensor_indexes.size() != slice_info_ptr->input_axis.size()) {
    REPORT_FFTS_ERROR("[GraphOptimizer][UpdateNodeInputAxis]Input cut tensor size not equal with cut axis.");
    return FAILED;
  }
  for (size_t i = 0; i < slice_info_ptr->input_tensor_indexes.size(); ++i) {
    ge::GeTensorDescPtr tensor_ptr = node->GetOpDesc()->MutableInputDesc(slice_info_ptr->input_tensor_indexes[i]);
    if (tensor_ptr == nullptr) {
      continue;
    }
    auto slice_axis = slice_info_ptr->input_axis[i];
    ge::GeShape& shape = tensor_ptr->MutableShape();
    shape.SetDim(slice_axis, -1);
    ge::GeShape ori_shape = tensor_ptr->GetOriginShape();
    ori_shape.SetDim(slice_axis, -1);
    tensor_ptr->SetOriginShape(ori_shape);
    FFTS_LOGD("Set anchor:%u, axis:%u dim to -1.", slice_info_ptr->input_tensor_indexes[i], slice_axis);
    std::vector<std::pair<int64_t, int64_t>> shape_range;
    tensor_ptr->GetShapeRange(shape_range);
    if (!shape_range.empty()) {
      if (slice_axis >= shape_range.size()) {
        FFTS_LOGE("[GraphOptimizer][UpdateNodeInputAxis]Tensor cut axis overflow shape range size.");
        return FAILED;
      }
      shape_range[slice_axis].first = (shape_range[slice_axis].first < 1) ? shape_range[slice_axis].first : 1;
      tensor_ptr->SetShapeRange(shape_range);
    }
    shape_range.clear();
    tensor_ptr->GetOriginShapeRange(shape_range);
    if (!shape_range.empty()) {
      if (slice_axis >= shape_range.size()) {
        FFTS_LOGE("[GraphOptimizer][UpdateNodeInputAxis]Tensor cut axis overflow shape range size.");
        return FAILED;
      }
      shape_range[slice_axis].first = (shape_range[slice_axis].first < 1) ? shape_range[slice_axis].first : 1;
      tensor_ptr->SetOriginShapeRange(shape_range);
    }
  }
  return SUCCESS;
}

static Status UpdateNodeOutputAxis(ge::NodePtr node, ffts::ThreadSliceMapPtr slice_info_ptr)
{
  if (slice_info_ptr->output_tensor_indexes.size() != slice_info_ptr->output_axis.size()) {
    FFTS_LOGE("[GraphOptimizer][UpdateNodeOutputAxis]Input cut tensor size not equal with cut axis.");
    return FAILED;
  }
  for (size_t i = 0; i < slice_info_ptr->output_tensor_indexes.size(); ++i) {
    ge::GeTensorDescPtr tensor_ptr = node->GetOpDesc()->MutableOutputDesc(slice_info_ptr->output_tensor_indexes[i]);
    if (tensor_ptr == nullptr) {
      continue;
    }
    auto slice_axis = slice_info_ptr->output_axis[i];
    ge::GeShape& shape = tensor_ptr->MutableShape();
    shape.SetDim(slice_axis, -1);
    ge::GeShape ori_shape = tensor_ptr->GetOriginShape();
    ori_shape.SetDim(slice_axis, -1);
    tensor_ptr->SetOriginShape(ori_shape);
    FFTS_LOGD("Set anchor:%u, axis:%u dim to -1.", slice_info_ptr->output_tensor_indexes[i], slice_axis);
    std::vector<std::pair<int64_t, int64_t>> shape_range;
    tensor_ptr->GetShapeRange(shape_range);
    if (!shape_range.empty()) {
      if (slice_axis >= shape_range.size()) {
        FFTS_LOGE("[GraphOptimizer][UpdateNodeOutputAxis]Tensor cut axis overflow shape range size.");
        return FAILED;
      }
      shape_range[slice_axis].first = (shape_range[slice_axis].first < 1) ? shape_range[slice_axis].first : 1;
      tensor_ptr->SetShapeRange(shape_range);
    }
    shape_range.clear();
    tensor_ptr->GetOriginShapeRange(shape_range);
    if (!shape_range.empty()) {
      if (slice_axis >= shape_range.size()) {
        FFTS_LOGE("[GraphOptimizer][UpdateNodeOutputAxis]Tensor cut axis overflow shape range size.");
        return FAILED;
      }
      shape_range[slice_axis].first = (shape_range[slice_axis].first < 1) ? shape_range[slice_axis].first : 1;
      tensor_ptr->SetOriginShapeRange(shape_range);
    }
  }
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::UpdateDyNodeAxis(ge::NodePtr node)
{
  if (node == nullptr) {
    return SUCCESS;
  }
  ffts::ThreadSliceMapPtr slice_info_ptr = nullptr;
  slice_info_ptr = node->GetOpDesc()->TryGetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr);
  if (slice_info_ptr == nullptr || (slice_info_ptr->thread_mode != kAutoMode) ||
      (slice_info_ptr->input_tensor_slice.size() != 0)) {
    FFTS_LOGD("No dynamic node do not need update.");
    return SUCCESS;
  }
  // through runtime2.0 manual or auto static
  if (sta_in_dy_flag_) {
    FFTS_LOGD("Node[%s] is Static in dynamic graph not need update.", node->GetName().c_str());
    return SUCCESS;
  }
  FFTS_LOGD("Update dynamic node:%s axis.", node->GetName().c_str());
  if (UpdateNodeInputAxis(node, slice_info_ptr) != SUCCESS) {
    FFTS_LOGE("[GraphOptimizer][UpdateDyNodeAxis]Update dynamic node input anchor failed.");
    return FAILED;
  }
  if (UpdateNodeOutputAxis(node, slice_info_ptr) != SUCCESS) {
    FFTS_LOGE("[GraphOptimizer][UpdateDyNodeAxis]Update dynamic node output anchor failed.");
    return FAILED;
  }
  (void)ge::AttrUtils::SetBool(node->GetOpDesc(), fe::ATTR_NAME_UNKNOWN_SHAPE, true);
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::CreateFunctionOpSubGraph(ge::NodePtr &function_node,
                                                        std::vector<ge::NodePtr> &node_vec,
                                                        EdgeLists &el,
                                                        std::shared_ptr<fe::GraphComm> &graph_comm_ptr) {
  FFTS_CHECK(node_vec.empty(), FFTS_LOGD("node_vec is null."), return FAILED);
  auto graph = node_vec[0]->GetOwnerComputeGraph();
  FFTS_CHECK_NOTNULL(graph);
  FFTS_LOGD("Ai-core sub graph name is %s.", graph->GetName().c_str());
  auto func_graph = function_node->GetOwnerComputeGraph();
  FFTS_CHECK_NOTNULL(func_graph);
  FFTS_LOGD("Func owner graph name is %s.", func_graph->GetName().c_str());
  ge::ComputeGraphPtr src_graph = graph->TryGetExtAttr(fe::kPartSrcGraph, ge::ComputeGraphPtr());
  FFTS_CHECK_NOTNULL(src_graph);
  FFTS_LOGD("Src graph name is %s", src_graph->GetName().c_str());
  auto root_graph = ge::GraphUtils::FindRootGraph(src_graph);
  FFTS_CHECK_NOTNULL(root_graph);
  FFTS_LOGD("Root graph name is %s", root_graph->GetName().c_str());
  std::unordered_set<std::string> node_name_set;
  for (auto &node : node_vec) {
    FFTS_CHECK_NOTNULL(node);
    node_name_set.emplace(node->GetName());
  }

  string sgt_graph_name = func_graph->GetName() + "_sgt_graph_" + std::to_string(sgt_graph_index_++);
  FFTS_LOGD("Function_node: %s, sgt graph name is %s", function_node->GetName().c_str(), sgt_graph_name.c_str());
  ge::CompleteGraphBuilder builder(sgt_graph_name, false);

  for (auto &node : node_vec) {
    FFTS_CHECK_NOTNULL(node);
    if (UpdateDyNodeAxis(node) != SUCCESS) {
      FFTS_LOGE("[GraphOptimizer][UpdateDyNodeAxis]Update dynamic node axis failed.");
      return FAILED;
    }
    /* Adds a node to the builder. Currently, only the input parameter op_desc
       is supported, and the connection information will be lost. Therefore,
       the AddDataLink interface needs to be invoked to re-establish the
       connection. */
    builder.AddNode(node->GetOpDesc());
    FFTS_LOGD("Begin re-establish connection of node[name:%s]. out data size is %d.",
              node->GetName().c_str(), node->GetAllOutDataAnchorsSize());
    (void)graph_comm_ptr->EstablishConnection(node, node_name_set, builder);
  }

  FFTS_LOGD("Input_edge_list size is %zu", el.input_edge_list.size());

  if (graph_comm_ptr->AddOuterDataEdgeInputs(el.input_edge_list, builder) != SUCCESS) {
    return FAILED;
  }

  if (graph_comm_ptr->AddOuterCtrlEdgeOutputs(el.output_ctrl_edge_list, builder) != SUCCESS ||
      graph_comm_ptr->AddOuterDataEdgeOutputs(el.output_edge_list, builder) != SUCCESS) {
    return FAILED;
  }

  builder.SetParentNode(function_node);
  ge::graphStatus status = ge::GRAPH_SUCCESS;
  string err_msg;
  auto sgt_graph = builder.Build(status, err_msg);
  if (status != ge::GRAPH_SUCCESS) {
    FFTS_LOGE("Build graph not success. status is : %d, err_msg is : %s.", status, err_msg.c_str());
    return FAILED;
  }
  FFTS_CHECK_NOTNULL(sgt_graph);
  sgt_graph->SetParentGraph(graph);
  sgt_graph->SetParentNode(function_node);
  ge::OpDescPtr function_op_desc = function_node->GetOpDesc();
  function_op_desc->AddSubgraphName(sgt_graph->GetName());
  function_op_desc->SetSubgraphInstanceName(0, sgt_graph->GetName());
  (void)ge::AttrUtils::SetStr(function_op_desc, "_ffts_plus_sub_graph", sgt_graph->GetName().c_str());
  (void)ge::AttrUtils::SetBool(function_op_desc, "_sgt_function_op", true);
  (void)ge::AttrUtils::SetStr(function_op_desc, kAttrCompositeEngineName, kFFTSPlusCoreName);
  (void)ge::AttrUtils::SetStr(function_op_desc, kAttrCompositeKernelLibName, kFFTSPlusCoreName);
  SetReuseInputAttr(function_op_desc);

  FFTS_CHECK(graph_comm_ptr->ConnectionSubGraphToRootGraph(sgt_graph, root_graph, ffts_lock_ptr_) != SUCCESS,
             FFTS_LOGW("ConnectionSubGraphToRootGraph FAIL"), return FAILED);

  std::unordered_set<ge::NodePtr> node_set(node_vec.begin(), node_vec.end());
  if (ge::GraphUtils::RemoveNodesWithoutRelink(graph, node_set) != ge::GRAPH_SUCCESS) {
    FFTS_LOGE("Remove nodes from graph without relink failed");
    return FAILED;
  }
  FFTS_LOGD("Create function op sub graph success");
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::TransSingleSubGraph(ge::ComputeGraph &graph, std::vector<ge::NodePtr> &node_vec,
                                                   std::unordered_set<ge::NodePtr> &node_set,
                                                   std::shared_ptr<fe::GraphComm> &graph_comm_ptr,
                                                   ge::NodePtr &part_node) {
  FFTS_LOGD("FFTSPlus TransSingleSubGraph enter");
  EdgeLists el;
  FFTS_CHECK_NOTNULL(graph_comm_ptr);
  if (graph_comm_ptr->GetFusionNodeEdgeList(node_vec, node_set, el.input_edge_list,
                                            el.output_edge_list) != SUCCESS) {
    FFTS_LOGE("GetFusionNodeEdgeList failed.");
    return FAILED;
  }

  if (graph_comm_ptr->GetFusionNodeCtrlEdgeList(node_vec, node_set, el.input_ctrl_edge_list,
                                                el.output_ctrl_edge_list) != SUCCESS) {
    FFTS_LOGE("GetFusionNodeCtrlEdgeList failed.");
    return FAILED;
  }

  ge::OpDescPtr function_op = CreateFunctionOp(node_vec);
  if (function_op == nullptr) {
    FFTS_LOGE("CreateFunctionOp failed.");
    return FAILED;
  }
  if (graph_comm_ptr->AddFunctionNodeInputDesc(function_op, el.input_edge_list) != SUCCESS) {
    FFTS_LOGE("Failed to AddFusionNodeInputDesc.");
    return FAILED;
  }

  if (graph_comm_ptr->AddFunctionNodeOutputDesc(function_op, el.output_edge_list) != SUCCESS) {
    FFTS_LOGE("Failed to AddFusionNodeOutputDesc.");
    return FAILED;
  }

  ge::NodePtr function_node = graph.AddNode(function_op);
  FFTS_CHECK_NOTNULL(function_node);

  // Merge Same scope node
  if (graph_comm_ptr->MergeFunctionNodeEdgeList(function_node, node_vec, el.input_edge_list,
                                                el.output_edge_list) != SUCCESS) {
    REPORT_FFTS_ERROR("MergeFusionNodeEdgeList for function node %s failed!", function_node->GetName().c_str());
    return FAILED;
  }
  if (graph_comm_ptr->MergeFusionNodeCtrlEdgeList(function_node, node_vec, el.input_ctrl_edge_list,
                                                  el.output_ctrl_edge_list) != SUCCESS) {
    REPORT_FFTS_ERROR("MergeFusionNodeCtrlEdgeList for function node %s failed!", function_node->GetName().c_str());
    return FAILED;
  }

  if (CreateFunctionOpSubGraph(function_node, node_vec, el, graph_comm_ptr) != SUCCESS) {
    REPORT_FFTS_ERROR("CreateFunctionOpSubGraph for functionn node %s failed!", function_node->GetName().c_str());
    return FAILED;
  }
  part_node = function_node;
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::GetSubGraphNodes(const ge::ComputeGraph &graph, SubGraphNodeMap &node_map) const {
  for (auto const &node : graph.GetDirectNode()) {
    FFTS_CHECK(node == nullptr, FFTS_LOGE("node is nullptr."), return FAILED);
    auto op_desc_ptr = node->GetOpDesc();
    FFTS_CHECK(op_desc_ptr == nullptr, FFTS_LOGE("node desc is nullptr."), return FAILED);
    uint32_t thread_scope_id = 0;
    (void)ge::AttrUtils::GetInt(op_desc_ptr, ge::ATTR_NAME_THREAD_SCOPE_ID, thread_scope_id);
    if (thread_scope_id == 0) {
      FFTS_LOGD("op %s is not belong to any subgraph.", node->GetName().c_str());
      continue;
    }

    if (op_desc_ptr->GetType() == PARTITIONEDCALL) {
      continue;
    }

    SubGraphNodeMap::iterator nodelist_it = node_map.find(thread_scope_id);
    if (nodelist_it == node_map.end()) {
      std::vector<ge::NodePtr> node_list_new;
      std::unordered_set<ge::NodePtr> node_set_new;
      node_list_new.push_back(node);
      node_set_new.emplace(node);
      std::pair<std::vector<ge::NodePtr>, std::unordered_set<ge::NodePtr>> new_item =
          std::make_pair(node_list_new, node_set_new);
      node_map.insert(std::pair<uint32_t, std::pair<std::vector<ge::NodePtr>, \
          std::unordered_set<ge::NodePtr>>>(thread_scope_id, new_item));
      FFTS_LOGD("add %u. op %s.", thread_scope_id, node->GetName().c_str());
    } else {
      nodelist_it->second.first.push_back(node);
      nodelist_it->second.second.emplace(node);
      FFTS_LOGD("op %s push back %u.", node->GetName().c_str(), thread_scope_id);
    }
  }
  return SUCCESS;
}

Status CheckIfUnknownSubGraph(ge::ComputeGraph& graph, bool &unknown_flag) {
  const auto sub_graph = graph.TryGetExtAttr(fe::kPartSrcGraph, ge::ComputeGraphPtr());
  FFTS_CHECK_NOTNULL(sub_graph);
  unknown_flag = ge::GraphUtils::IsUnknownShapeGraph(sub_graph);
  FFTS_LOGD("Graph[%s]'s owner subgraph[%s]'s unknown flag is[%d].", graph.GetName().c_str(),
            sub_graph->GetName().c_str(), unknown_flag);
  return SUCCESS;
}

bool IsFullStaticInDynamicGraph(bool unknown_flag, const std::vector<ge::NodePtr> &node_vec) {
  if (!unknown_flag) {
    return false;
  }
  for (const ge::NodePtr &node : node_vec) {
    if (fe::UnknownShapeUtils::IsUnknownShapeOp(*node->GetOpDesc())) {
      FFTS_LOGD("Node[%s] is unknown.", node->GetName().c_str());
      return false;
    }
  }
  FFTS_LOGD("Full static in dynamic graph.");
  return true;
}

Status FFTSPlusGraphOptimizer::TransSubGraphToFunctionOp(ge::ComputeGraph& graph) {
  SubGraphNodeMap node_map;
  if (GetSubGraphNodes(graph, node_map) != SUCCESS) {
    FFTS_LOGW("Get SubGraph Nodes failed, graph %s.", graph.GetName().c_str());
    return FAILED;
  }
  FFTS_LOGD("TransSubGraphToFunctionOp subgraph %s.", graph.GetName().c_str());
  std::shared_ptr<fe::GraphComm> graph_comm_ptr = nullptr;
  FFTS_MAKE_SHARED(graph_comm_ptr = std::make_shared<fe::GraphComm>(kFFTSPlusCoreName, ffts_lock_ptr_),
                 return FAILED);
  FFTS_CHECK(graph_comm_ptr == nullptr, FFTS_LOGW("graphCommPtr is nullptr."), return FAILED);
  if (graph_comm_ptr->Initialize() != SUCCESS) {
    FFTS_LOGW("FFTSPlus GraphComm initialize failed, graph %s.", graph.GetName().c_str());
    return FAILED;
  }
  bool unknown_flag = false;
  FFTS_CHECK(CheckIfUnknownSubGraph(graph, unknown_flag) != SUCCESS, FFTS_LOGW("Get unknown flag failed."),
             return FAILED);
  for (auto &it : node_map) {
    sta_in_dy_flag_ = IsFullStaticInDynamicGraph(unknown_flag, it.second.first);
    std::vector<ge::NodePtr> &node_vec = it.second.first;
    std::unordered_set<ge::NodePtr> &node_set = it.second.second;
    ge::NodePtr part_node = nullptr;
    if (TransSingleSubGraph(graph, node_vec, node_set, graph_comm_ptr, part_node) != SUCCESS) {
      REPORT_FFTS_ERROR("Get SubGraph Nodes failed, graph %s.", graph.GetName().c_str());
      return FAILED;
    }
    (void) ge::AttrUtils::SetInt(part_node->GetOpDesc(), kPartitionScopeId, it.first);
    (void)ge::AttrUtils::SetBool(part_node->GetOpDesc(), kFFTSPlusInDynamic, unknown_flag);
  }
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::MakeupSingleopsToFunctionOp(ge::ComputeGraph& graph) {
  std::string policy;
  (void)ge::GetContext().GetOption(ge::MEMORY_OPTIMIZATION_POLICY, policy);
  if (policy == kMemoryPriority) {
    FFTS_LOGD("The current mode is %s, you don't need to make up single ops to function op in graph[%s].",
              policy.c_str(), graph.GetName().c_str());
    return SUCCESS;
  }

  FFTSGraphPartition ffts_partition;
  bool unknown_flag = true;
  (void)CheckIfUnknownSubGraph(graph, unknown_flag);
  if (unknown_flag) {
    FFTS_LOGD("MakeupSingleopsToFunctionOp %s is unknown graph", graph.GetName().c_str());
    return SUCCESS;
  }
  ge::ComputeGraphPtr graph_ptr;
  FFTS_MAKE_SHARED(graph_ptr = std::make_shared<ge::ComputeGraph>(graph), return FAILED);
  if (ffts_partition.StaticSplit(graph_ptr) != SUCCESS) {
    FFTS_LOGW("Partition graph %s failed", graph.GetName().c_str());
    return FAILED;
  }
  if (TransSubGraphToFunctionOp(graph) != SUCCESS) {
    FFTS_LOGW("TransSubGraphToFunctionOp failed, graph %s.", graph.GetName().c_str());
    return FAILED;
  }
  FFTS_LOGD("MakeupSingleopsToFunctionOp subgraph %s succ.", graph.GetName().c_str());
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::OptimizeGraphBeforeBuild(ge::ComputeGraph &graph) {
  FFTS_TIMECOST_START(OptimizeGraphBeforeBuild);
  FFTS_LOGD("Begin to OptimizeGraphBeforeBuild [%s].", graph_optimizer_attr_.engineName.c_str());
  FFTS_TIMECOST_START(SgtWindowSizeOptFunc);
  auto ffts_manual_subgraph_flag = false;
  for (const auto &subgraph : graph.GetAllSubgraphs()) {
    if (subgraph != nullptr) {
      if (JudgeSubGraphFftsMode(*(subgraph.get()))) {
        ffts_manual_subgraph_flag = true;
        FFTS_LOGD("find ffts manual sub graph:%s", subgraph->GetName().c_str());
        break;
      }
    }
  }
  if (ffts_manual_subgraph_flag) {
    auto func = GetWindowSizeOptimizeFunc();
    if (func != nullptr) {
      if (func(graph) != tune::SUCCESS) {
        FFTS_LOGW("Failed to optimize window size for graph:%s", graph.GetName().c_str());
      }
    }
  }
  FFTS_TIMECOST_END(SgtWindowSizeOptFunc, "OptimizeGraphBeforeBuild::SgtWindowSizeOptFunc");
  if (ffts_manual_subgraph_flag) {
    CacheManager::SetPersistWeightForGraph(graph);
  }
  Status ret = CacheOptionJudge(graph);
  if (ret != SUCCESS) {
    return ret;
  }
  for (auto const &node : graph.GetDirectNode()) {
    FFTS_CHECK_NOTNULL(node);
    auto op_desc_ptr = node->GetOpDesc();
    if (!ge::AttrUtils::SetBool(op_desc_ptr, kNoMemReuse, true)) {
      FFTS_LOGE("Set not mem reuse attr of node %s failed.", op_desc_ptr->GetName().c_str());
      return FAILED;
    }
    if (!ge::AttrUtils::SetBool(op_desc_ptr, kNoStreamSplit, true)) {
      FFTS_LOGE("Set not stream split attr of node %s failed.", op_desc_ptr->GetName().c_str());
      return FAILED;
    }
  }
  FFTS_TIMECOST_END(OptimizeGraphBeforeBuild, "FFTSPlusGraphOptimizer::OptimizeGraphBeforeBuild");
  return SUCCESS;
}

Status FFTSPlusGraphOptimizer::InitLibPath() {
  Dl_info dl_info;
  EngineManager &(*instance_ptr)(const std::string &) = &EngineManager::Instance;
  if (dladdr(reinterpret_cast<void *>(instance_ptr), &dl_info) == 0) {
    REPORT_FFTS_ERROR("[GraphOpt][Init][InitLibPath] Failed to get so file path.");
    return FAILED;
  } else {
    std::string so_path = dl_info.dli_fname;
    FFTS_LOGD("Libfe so file path is %s.", so_path.c_str());

    if (so_path.empty()) {
      REPORT_FFTS_ERROR("[GraphOpt][Init][InitLibPath] So file path is empty.");
      return FAILED;
    }

    lib_path_ = RealPath(so_path);
    int32_t pos = lib_path_.rfind('/');
    if (pos < 0) {
      REPORT_FFTS_ERROR("[GraphOpt][Init][InitLibPath] The path of current so file dose not contain /.");
      return FAILED;
    }

    lib_path_ = lib_path_.substr(0, pos + 1);
  }
  FFTS_LOGD("The real path of libfe is: %s", lib_path_.c_str());
  return SUCCESS;
}

bool FFTSPlusGraphOptimizer::JudgeSubGraphFftsMode(ge::ComputeGraph &graph) const {
  FFTS_LOGD("JudgeSubGraphFftsMode graph:%s", graph.GetName().c_str());
  ffts::ThreadSliceMapPtr slice_info_ptr = nullptr;
  for (auto &node : graph.GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    auto opdesc = node->GetOpDesc();
    slice_info_ptr = opdesc->TryGetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr);
    if (slice_info_ptr == nullptr) {
      continue;
    }
    uint32_t thread_mode = 0U;
    bool ffts_flag = false;
    if ((ge::AttrUtils::GetBool(opdesc, ffts::kTypeFFTSPlus, ffts_flag)) &&
        (ge::AttrUtils::GetInt(opdesc, ffts::kThreadMode, thread_mode))) {
      FFTS_LOGD("JudgeSubGraphFftsMode node:%s, ffts_flag:%d %u", node->GetName().c_str(), ffts_flag, thread_mode);
      if (ffts_flag && thread_mode == 0U) {
        return true;
      }
    }
  }
  return false;
}

Status FFTSPlusGraphOptimizer::CacheOptionJudge(ge::ComputeGraph& graph) const {
  Status ret = CacheManager::SetCacheOperation(graph);
  if (ret != SUCCESS) {
    REPORT_FFTS_ERROR("[WholeGraphOpt][CacheOptionJudge][SetCacheOperate] Failed to set cache operation on graph [%s].",
                      graph.GetName().c_str());
    return ret;
  }

  for (auto &node : graph.GetAllNodes()) {
    CacheManager::HandleCachePersist(node);
  }
  return SUCCESS;
}
}  // namespace ffts
