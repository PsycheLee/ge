/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/base_buffer_fusion_pass_runner.h"
#include "common/scope_allocator.h"
#include "common/op_info_common.h"
#include "common/platform_utils.h"
#include "common/util/trace_manager/trace_manager.h"
#include "graph_optimizer/ub_fusion/tbe_pass/ub_pass_slice_info/ub_pass_slice_info_manager.h"

namespace fe {
namespace {
constexpr char const *kPassNameUbAttr = "pass_name_ub";
constexpr char const *kAttrAutoFusionPattern = "_auto_fusion_pattern";
constexpr char const *kAiCore = "AiCore";
const std::unordered_set<std::string> kNoneOpTypeVec = {"StridedRead", "StridedWrite"};
bool CompareByNodeId(const ge::NodePtr &left_node, const ge::NodePtr &right_node) {
  if (left_node == nullptr || right_node == nullptr) {
    return false;
  }
  return left_node->GetOpDesc()->GetId() < right_node->GetOpDesc()->GetId();
}
}

BaseBufferFusionPassRunner::BaseBufferFusionPassRunner(const std::string &pass_name,
    BufferFusionPassBase *(*create_fn)(), const FusionCycleDetectorPtr &fusion_cycle_detector)
    : pass_name_(pass_name), fusion_cycle_detector_(fusion_cycle_detector), is_fusion_check_(false) {
  buffer_fusion_pass_base_ptr_ = std::unique_ptr<BufferFusionPassBase>(create_fn());
  buffer_fusion_pass_base_ptr_->SetName(pass_name);
}

BaseBufferFusionPassRunner::BaseBufferFusionPassRunner(const std::string &pass_name,
    BufferFusionPassBase *(*create_fn)(), const FusionCycleDetectorPtr &fusion_cycle_detector,
    const OpCompilerPtr &op_compiler) : pass_name_(pass_name), fusion_cycle_detector_(fusion_cycle_detector),
                                        is_fusion_check_(true), op_compiler_(op_compiler) {
  buffer_fusion_pass_base_ptr_ = std::unique_ptr<BufferFusionPassBase>(create_fn());
  buffer_fusion_pass_base_ptr_->SetName(pass_name);
}

BaseBufferFusionPassRunner::BaseBufferFusionPassRunner(const std::string &pass_name,
    BufferFusionPassBase *(*create_fn)(), const FusionCycleDetectorPtr &fusion_cycle_detector,
    const bool is_fusion_check, const OpCompilerPtr &op_compiler) : pass_name_(pass_name),
    fusion_cycle_detector_(fusion_cycle_detector), is_fusion_check_(is_fusion_check), op_compiler_(op_compiler) {
  buffer_fusion_pass_base_ptr_ = std::unique_ptr<BufferFusionPassBase>(create_fn());
  buffer_fusion_pass_base_ptr_->SetName(pass_name);
}

BaseBufferFusionPassRunner::~BaseBufferFusionPassRunner() {}

Status BaseBufferFusionPassRunner::Run(const ge::ComputeGraph &graph) {
  // 1. get fusion pattern
  std::vector<BufferFusionPattern *> patterns;
  GetFusionPatterns(patterns);
  if (patterns.empty()) {
    FE_LOGD("The define patterns of buffer fusion pass[%s] is empty.", GetPassName().c_str());
    return SUCCESS;
  }
  if (is_fusion_check_) {
    BackUpCycleDetector(); // back up cycle data before match pattern if do fusion check
  }
  // 2. get fusion nodes map by all patterns
  // match result, scope id - nodes
  std::map<int64_t, std::vector<ge::NodePtr>> match_nodes_map;
  for (BufferFusionPattern *pattern : patterns) {
    if (pattern == nullptr) {
      continue;
    }
    if (pattern->GetErrorCnt() > 0) {
      FE_LOGW("Params of pattern [%s] is invalid, error count is [%ld].",
              pattern->GetName().c_str(), pattern->GetErrorCnt());
      continue;
    }
    ge::TraceOwnerGuard guard(FE_MODULE_NAME, pattern->GetName(), graph.GetName());
    // 3. get matched nodes by each pattern
    if (MatchEachPattern(graph, *pattern, match_nodes_map) != SUCCESS) {
      FE_LOGW("Fail to match nodes with pattern[%s] of fusion pass[%s].",
              pattern->GetName().c_str(), GetPassName().c_str());
      continue;
    }
  }

  // 4. release fusion patterns
  ReleaseFusionPatterns(patterns);

  // 5. fusion check
  if (is_fusion_check_) {
    // compile check
    bool has_rollback_fusion = false;
    if (FusionCheck(match_nodes_map, has_rollback_fusion) != SUCCESS) {
      return FAILED;
    }
    // if existed rollback fusion, restore the data before match pattern and update it with the fusion nodes
    if (has_rollback_fusion) {
      RollbackCycleDetector(graph, match_nodes_map);
    }
  }

  // 6. calc slice info
  bool is_set_slice_info = true;
  (void)ge::AttrUtils::GetBool(graph, kNeedSetSliceInfo, is_set_slice_info);
  if (is_set_slice_info) {
    for (std::pair<const int64_t, std::vector<ge::NodePtr>> &fusion_nodes_pair : match_nodes_map) {
      CalcSliceInfo(fusion_nodes_pair.second);
    }
  }
  // 7. set pass name attr
  for (const std::pair<const int64_t, std::vector<ge::NodePtr>> &fusion_nodes_pair : match_nodes_map) {
    SetFusionNodesPassNameAttr(fusion_nodes_pair.second);
  }
  return SUCCESS;
}

void BaseBufferFusionPassRunner::GetFusionPatterns(std::vector<BufferFusionPattern *> &patterns) const {
  if (buffer_fusion_pass_base_ptr_ == nullptr) {
    return;
  }
  patterns = buffer_fusion_pass_base_ptr_->DefinePatterns();
}

void BaseBufferFusionPassRunner::ReleaseFusionPatterns(std::vector<BufferFusionPattern *> &patterns) {
  for (BufferFusionPattern *pattern : patterns) {
    if (pattern != nullptr) {
      delete (pattern);
      pattern = nullptr;
    }
  }
}

bool BaseBufferFusionPassRunner::IsNodeFusible(const ge::NodePtr &node) const {
  if (node == nullptr) {
    return false;
  }
  if (ScopeAllocator::Instance().HasScopeAttr(node->GetOpDesc())) {
    return false;
  }
  if (!IsTbeOp(node)) {
    return false;
  }
  if (IsThread1Node(node)) {
    return false;
  }
  if (IsDumpableOp(node->GetOpDesc())) {
    FE_LOGD("Op[%s, %s] is set dumpable flag.", node->GetNamePtr(), node->GetTypePtr());
    return false;
  }
  return true;
}

bool BaseBufferFusionPassRunner::IsNodePatternMatched(const ge::NodePtr &node,
                                                      const std::vector<std::string> &patterns) {
  if (node == nullptr) {
    return false;
  }
  std::string op_pattern;
  (void)ge::AttrUtils::GetStr(node->GetOpDesc(), kOpPattern, op_pattern);
  if (op_pattern.empty()) {
    return false;
  }
  return std::find(patterns.begin(), patterns.end(), op_pattern) != patterns.end();
}

const BufferFusionOpDesc* BaseBufferFusionPassRunner::GetMatchedFusionDesc(const ge::NodePtr &node,
                                                                           const BufferFusionPattern &pattern,
                                                                           const BufferFusionMapping &mapping) {
  for (const BufferFusionOpDesc *op_desc : pattern.GetOpDescs()) {
    if (op_desc == nullptr) {
      continue;
    }
    if (!IsNodePatternMatched(node, op_desc->types)) {
      continue;
    }
    // if repeate_max is -1, we treat it as unlimite
    if (op_desc->repeate_max > 0) {
      auto iter = mapping.find(op_desc);
      if (iter != mapping.end() && iter->second.size() >= static_cast<size_t>(op_desc->repeate_max)) {
        continue;
      }
    }
    return op_desc;
  }
  return nullptr;
}

void BaseBufferFusionPassRunner::AddNodeToMapping(const ge::NodePtr &node, const BufferFusionOpDesc *op_desc,
                                                  BufferFusionMapping &mapping) {
  auto iter = mapping.find(op_desc);
  if (iter != mapping.end()) {
    iter->second.push_back(node);
  } else {
    std::vector<ge::NodePtr> node_vec = {node};
    mapping.emplace(op_desc, node_vec);
  }
}

UBFusionType BaseBufferFusionPassRunner::GetUBFusionType(const BufferFusionMapping &mapping) const {
  CubeVecStateNew cv_state = PlatformUtils::Instance().GetCubeVecState();
  ISAArchVersion isa_arch_version = PlatformUtils::Instance().GetIsaArchVersion();
  std::vector<ge::NodePtr> fusion_nodes = buffer_fusion_pass_base_ptr_->GetMatchedNodes(mapping);
  bool cube_vector_both_exist = IsCubeVecAllExist(fusion_nodes);
  /*
   * In 310B scene, If CV arch is split and cube vector op all exists, no need fuse
   */
  if (isa_arch_version == ISAArchVersion::EN_ISA_ARCH_V300) {
    if (cv_state == CubeVecStateNew::CUBE_VEC_SPLIT && cube_vector_both_exist) {
      return UBFusionType::FUSION_TYPE_NONE;
    }
    return UBFusionType::FUSION_TYPE_UB;
  }
  if (cv_state == CubeVecStateNew::CUBE_VEC_FUSE || cv_state == CubeVecStateNew::CUBE_VEC_UNKNOWN) {
    return UBFusionType::FUSION_TYPE_UB;
  }
  if (cv_state == CubeVecStateNew::CUBE_VEC_SPLIT && PlatformUtils::Instance().IsHardwareSupportCoreSync()) {
    if (cube_vector_both_exist) {
      return UBFusionType::FUSION_TYPE_MIXL2;
    }
  }
  return UBFusionType::FUSION_TYPE_UB;
}

bool BaseBufferFusionPassRunner::IsCubeVecAllExist(const vector<ge::NodePtr> &fusion_nodes) {
  bool find_cube_op = false;
  bool find_vector_op = false;
  for (const auto &node : fusion_nodes) {
    if (node == nullptr || node->GetType() == TRANSDATA) {
      continue;
    }
    if (kNoneOpTypeVec.count(node->GetType()) > 0U) {
      return false;
    }
    if (find_cube_op && find_vector_op) {
      break;
    }
    std::string core_type;
    (void)ge::AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_CUBE_VECTOR_CORE_TYPE, core_type);
    if (core_type == kAiCore) {
      find_cube_op = true;
    } else {
      find_vector_op = true;
    }
  }

  return find_cube_op && find_vector_op;
}

Status BaseBufferFusionPassRunner::GetFusionNodesByMapping(const ge::NodePtr &first_node,
                                                           const BufferFusionMapping &mapping,
                                                           std::vector<ge::NodePtr> &fusion_nodes) const {
  UBFusionType fusion_type = GetUBFusionType(mapping);
  Status status = SUCCESS;
  if (fusion_type == UBFusionType::FUSION_TYPE_UB) {
    status = buffer_fusion_pass_base_ptr_->GetFusionNodes(mapping, fusion_nodes);
  } else if (fusion_type == UBFusionType::FUSION_TYPE_MIXL2) {
    status = buffer_fusion_pass_base_ptr_->GetMixl2FusionNodes(mapping, fusion_nodes);
    bool is_ffts_plus = false;
    (void)ge::AttrUtils::GetBool(first_node->GetOpDesc(), kTypeFFTSPlus, is_ffts_plus);
    if (!is_ffts_plus && kMixL2PassName.count(pass_name_) > 0U) {
      fusion_nodes.clear();
      status = buffer_fusion_pass_base_ptr_->GetFusionNodes(mapping, fusion_nodes);
    }
  }
  return status;
}

void BaseBufferFusionPassRunner::CalcSliceInfo(std::vector<ge::NodePtr> &fusion_nodes) const {
  CalcSliceInfo(buffer_fusion_pass_base_ptr_, fusion_nodes);
}

void BaseBufferFusionPassRunner::CalcSliceInfo(const BufferFusionPassBasePtr &buffer_fusion_pass_base_ptr,
                                               std::vector<ge::NodePtr> &fusion_nodes) {
  ge::NodePtr first_node = fusion_nodes.at(0);
  if (first_node == nullptr) {
    return;
  }

  std::string slice_info_str;
  (void)ge::AttrUtils::GetStr(first_node->GetOpDesc(), FUSION_OP_SLICE_INFO, slice_info_str);
  if (!slice_info_str.empty()) {
    FE_LOGD("FusionOp's slice info has been set, no need to calculate again.");
    return;
  }

  OpCalcInfo op_calc_info;
  if (!op_calc_info.Initialize()) {
    REPORT_FE_ERROR("[SubGraphOpt][UB][CalcSliceInfo] op_calc_info initialize failed");
    return;
  }

  // adopt TopologicalSorting first to ensure that input/output indexes for fusionOp can be calculated correctlly
  vector<ge::NodePtr> sorted_fusion_nodes;
  bool enable_stratege1 = TopoSortForFusionNodes(fusion_nodes, sorted_fusion_nodes);
  // CalcFusionOpSliceInfo() may be implemented in fusion passes to calculate slice info,
  // mainlly for passes defined in cann
  bool enable_stratege2 = false;
  if (enable_stratege1) {
    enable_stratege2 = (!Stratege1(buffer_fusion_pass_base_ptr, sorted_fusion_nodes, op_calc_info));
  }
  // if stratege1 runs failed, adopt default fusionOpSliceInfo calculation process, mainlly for passes defined in fe
  bool enable_stratege3 = true;
  if (enable_stratege2) {
    enable_stratege3 = (!Stratege2(sorted_fusion_nodes, op_calc_info));
  }
  // if above strateges run failed, adopt default fusionOpSliceInfo calculation process,
  // only for passes containing conv2d node
  if (enable_stratege3) {
    UbPassSliceInfoManager::SetSliceInfoForFusionNodes(fusion_nodes);
  }
}

bool BaseBufferFusionPassRunner::Stratege1(const BufferFusionPassBasePtr &buffer_fusion_pass_base_ptr,
                                           vector<ge::NodePtr> &sorted_fusion_nodes,
                                           OpCalcInfo &op_calc_info) {
  if (buffer_fusion_pass_base_ptr != nullptr  &&
      buffer_fusion_pass_base_ptr->CalcFusionOpSliceInfo(sorted_fusion_nodes, op_calc_info) != SUCCESS) {
    vector<AxisSplitMap> empty_map;
    op_calc_info.SetAxisSplitMaps(empty_map);
  }
  // set sliceinfo for fusionOp
  if (op_calc_info.GetAxisSplitMaps().size() != 0) {
    SetOpSliceInfoForFusionOp(sorted_fusion_nodes, op_calc_info);
    FE_LOGD("Succeed to calculate op_slice info by Stratege1.");
    return true;
  } else {
    FE_LOGD("Failed to calculate op_slice info by Stratege1.");
    return false;
  }
}

bool BaseBufferFusionPassRunner::Stratege2(std::vector<ge::NodePtr> &sorted_fusion_nodes,
                                           OpCalcInfo &op_calc_info) {
  for (auto &fusion_node : sorted_fusion_nodes) {
    if (fusion_node == nullptr) {
      return false;
    }
    std::string op_pattern;
    (void)ge::AttrUtils::GetStr(fusion_node->GetOpDesc(), kOpPattern, op_pattern);
    bool condition = (UbPassSliceInfoManager::CheckOpPatternSupport(op_pattern) &&
                      UpdateOpSliceInfoForSpecificOp(fusion_node, op_pattern));
    if (!condition) {
      FE_LOGD("Not support op_pattern [%s], Stratege2 run failed.", op_pattern.c_str());
      return false;
    }
  }
  if (UbPassSliceInfoManager::CalcSliceInfoForFusionOp(sorted_fusion_nodes, op_calc_info) != SUCCESS) {
    vector<AxisSplitMap> empty_map;
    op_calc_info.SetAxisSplitMaps(empty_map);
  }
  // set sliceinfo for fusionOp
  if (op_calc_info.GetAxisSplitMaps().size() != 0) {
    SetOpSliceInfoForFusionOp(sorted_fusion_nodes, op_calc_info);
    FE_LOGD("Succeed to calculate op_slice info by Stratege2.");
    return true;
  } else {
    FE_LOGD("Failed to calculate op_slice info by Stratege2.");
    return false;
  }
}

bool BaseBufferFusionPassRunner::UpdateOpSliceInfoForSpecificOp(const ge::NodePtr &fusion_node,
                                                                const std::string &op_pattern) {
  if (UbPassSliceInfoManager::CheckOpPatternSliceInfoUpdate(op_pattern)) {
    // refine op_slice_info for some specified op_pattern
    auto iter = op_pattern_to_matched_map.find(op_pattern);
    UbMatchedType matched_pattern =
        ((iter == op_pattern_to_matched_map.end()) ? UbMatchedType::MATCHED_RESERVED : iter->second);
    size_t tmp_val = 0;
    auto slice_info_base_ptr =
        UbPassSliceInfoManager::SwitchSliceInfoPtrByPattern(matched_pattern, fusion_node, tmp_val);
    if (slice_info_base_ptr == nullptr || slice_info_base_ptr->ModifySliceInfoByPattern(fusion_node) != SUCCESS) {
      return false;
    }
  }
  return true;
}

void BaseBufferFusionPassRunner::SetOpSliceInfoForFusionOp(const std::vector<ge::NodePtr> &fusion_nodes,
                                                           OpCalcInfo &op_calc_info) {
  std::string op_calc_info_str;
  SetFusionOpSliceInfoToJson(op_calc_info, op_calc_info_str);
  for (const ge::NodePtr &fusion_node : fusion_nodes) {
    (void)ge::AttrUtils::SetStr(fusion_node->GetOpDesc(), FUSION_OP_SLICE_INFO, op_calc_info_str);
  }
}

int64_t BaseBufferFusionPassRunner::SetFusionNodesScopeId(const std::vector<ge::NodePtr> &fusion_nodes) {
  int64_t scope_id = ScopeAllocator::Instance().AllocateScopeId();
  for (const ge::NodePtr &node : fusion_nodes) {
    if (node == nullptr) {
      continue;
    }
    (void)ScopeAllocator::SetScopeAttr(node->GetOpDesc(), scope_id);
  }
  FE_LOGD("Set scope id[%ld] attr for fusion nodes[%s].", scope_id, GetFusionNodesDescStr(fusion_nodes).c_str());
  return scope_id;
}

void BaseBufferFusionPassRunner::SetSingleOpUbPassNameAttr(const ge::NodePtr &node) const {
  if (node == nullptr) {
    return;
  }
  std::vector<string> single_op_pass_name;
  (void)ge::AttrUtils::GetListStr(node->GetOpDesc(), kSingleOpUbPassNameAttr, single_op_pass_name);
  single_op_pass_name.emplace_back(pass_name_);
  (void)ge::AttrUtils::SetListStr(node->GetOpDesc(), kSingleOpUbPassNameAttr, single_op_pass_name);
  FE_LOGD("Add single op pass name[%s] for node[%s, %s].", pass_name_.c_str(), node->GetNamePtr(), node->GetTypePtr());
}

void BaseBufferFusionPassRunner::SetFusionNodesPassNameAttr(const std::vector<ge::NodePtr> &fusion_nodes) const {
  for (const ge::NodePtr &node : fusion_nodes) {
    if (node == nullptr) {
      continue;
    }
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kPassNameUbAttr, pass_name_);
    FE_LOGD("Node[%s]: set pass_name[%s] successfully.", node->GetName().c_str(), pass_name_.c_str());
  }
}

bool BaseBufferFusionPassRunner::IsNodeDataFlowConnected(const ge::NodePtr &node_a, const ge::NodePtr &node_b) const {
  if (fusion_cycle_detector_ == nullptr) {
    return false;
  }
  return fusion_cycle_detector_->IsDataFlowConnected(node_a, node_b);
}

Status BaseBufferFusionPassRunner::UpdateCycleDetector(const ge::ComputeGraph &graph,
                                                       const vector<ge::NodePtr> &fusion_nodes) {
  FE_CHECK_NOTNULL(fusion_cycle_detector_);
  return fusion_cycle_detector_->UpdateConnectionMatrix(graph, fusion_nodes);
}

void BaseBufferFusionPassRunner::BackUpCycleDetector() {
  if (fusion_cycle_detector_ == nullptr) {
    return;
  }
  fusion_cycle_detector_->BackupConnectionMatrix();
}

void BaseBufferFusionPassRunner::RestoreCycleDetector() {
  if (fusion_cycle_detector_ == nullptr) {
    return;
  }
  fusion_cycle_detector_->RestoreConnectionMatrix();
}

void BaseBufferFusionPassRunner::GetFusionNodesMap(const ge::ComputeGraph &graph,
                                                   std::map<int64_t, std::vector<ge::NodePtr>> &fusion_nodes_map) {
  for (const ge::NodePtr &node : graph.GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    int64_t scope_id = 0;
    if (!ScopeAllocator::Instance().GetScopeAttr(node->GetOpDesc(), scope_id)) {
      continue;
    }
    auto iter = fusion_nodes_map.find(scope_id);
    if (iter != fusion_nodes_map.end()) {
      iter->second.push_back(node);
    } else {
      std::vector<ge::NodePtr> nodes_vec = { node };
      fusion_nodes_map.emplace(scope_id, nodes_vec);
    }
  }
}

bool BaseBufferFusionPassRunner::TopoSortForFusionNodes(const std::vector<ge::NodePtr> &fusion_nodes,
                                                        std::vector<ge::NodePtr> &sorted_fusion_nodes) {
  for (auto &fusion_node : fusion_nodes) {
    // check opDesc to ensure that there exists no nullptr when sorting
    if (fusion_node == nullptr || fusion_node->GetOpDesc() == nullptr) {
      return false;
    }
    sorted_fusion_nodes.push_back(fusion_node);
  }
  std::sort(sorted_fusion_nodes.begin(), sorted_fusion_nodes.end(), CompareByNodeId);
  return true;
}

void BaseBufferFusionPassRunner::TopoSortForFusionNodes(std::vector<ge::NodePtr> &fusion_nodes) {
  if (fusion_nodes.empty()) {
    return;
  }
  std::sort(fusion_nodes.begin(), fusion_nodes.end(), CompareByNodeId);
}

Status BaseBufferFusionPassRunner::FusionCheck(std::map<int64_t, std::vector<ge::NodePtr>> &match_nodes_map,
                                               bool &has_rollback_fusion) const {
  if (op_compiler_ == nullptr) {
    FE_LOGE("Op compiler is null.");
    return FAILED;
  }
  std::vector<ge::NodePtr> compile_failed_nodes;
  CompileInfoParam compile_info(compile_failed_nodes);
  for (const std::pair<const int64_t, std::vector<ge::NodePtr>> &nodes_pair : match_nodes_map) {
    std::vector<ge::Node *> nodes;
    for (const ge::NodePtr &node : nodes_pair.second) {
      (void)ge::AttrUtils::SetBool(node->GetOpDesc(), kAttrAutoFusionPattern, true);
      nodes.push_back(node.get());
    }
    compile_info.fusion_nodes_map.emplace(nodes_pair.first, nodes);
  }
  compile_info.is_fusion_check = true;
  Status status = op_compiler_->CompileOpOnly(compile_info);
  if (status != SUCCESS) {
    REPORT_FE_ERROR("Fail to check whether nodes can be fused during buffer fusion pass matching.");
    return status;
  }
  // atfer compile clear attr, clear auto fusion pattern attr if node does not have scope id attr
  for (auto iter = match_nodes_map.begin(); iter != match_nodes_map.end();) {
    bool fusion_check = true;
    for (const ge::NodePtr &node : iter->second) {
      if (!ScopeAllocator::Instance().HasScopeAttr(node->GetOpDesc())) {
        fusion_check = false;
        node->GetOpDesc()->DelAttr(kAttrAutoFusionPattern);
      }
    }
    if (!fusion_check) {
      FE_LOGD("Fusion nodes[%s] with scope id[%ld] can not be fusion after fusion check.",
              GetFusionNodesDescStr(iter->second).c_str(), iter->first);
      iter = match_nodes_map.erase(iter);
      has_rollback_fusion = true;
      continue;
    }
    iter++;
  }
  return SUCCESS;
}

void BaseBufferFusionPassRunner::RollbackCycleDetector(const ge::ComputeGraph &graph,
    const std::map<int64_t, std::vector<ge::NodePtr>> &fusion_nodes_map) {
  RestoreCycleDetector();
  for (const std::pair<int64_t, std::vector<ge::NodePtr>> &fusion_nodes : fusion_nodes_map) {
    (void)UpdateCycleDetector(graph, fusion_nodes.second);
  }
}

Status BaseBufferFusionPassRunner::CheckMatchedNodesCanFusion(const BufferFusionNodeDescMap &fusion_nodes,
                                                              const ge::NodePtr &next_node) {
  return buffer_fusion_pass_base_ptr_->CheckNodeCanFusion(fusion_nodes, next_node);
}

Status BaseBufferFusionPassRunner::GetFusionNodes(const BufferFusionMapping &mapping,
                                                  std::vector<ge::NodePtr> &fusion_nodes) const {
  FE_CHECK_NOTNULL(buffer_fusion_pass_base_ptr_);
  return buffer_fusion_pass_base_ptr_->GetFusionNodes(mapping, fusion_nodes);
}

const std::string& BaseBufferFusionPassRunner::GetPassName() const {
  return pass_name_;
}

FusionCycleDetectorPtr BaseBufferFusionPassRunner::GetFusionCycleDetectorPtr() const {
  return fusion_cycle_detector_;
}
}
