/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fixpipe_pre_quant_pass.h"
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "common/aicore_util_constants.h"
#include "common/platform_utils.h"
#include "common/math_util.h"
#include "common/op_info_common.h"
#include "platform/platform_info.h"
#include "fixpipe_common.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/node_optimize/checker/node_optimize_checker_base.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "fusion_rule_manager/fusion_cycle_detector.h"
#include "register/graph_optimizer/fusion_common/graph_pass_util.h"

namespace fe {
namespace{
  constexpr int MULTI_OUT_RELU_LIMIT = 2;
} // namespace

static const string FIXPIPE_PRE_QUANT_PASS_NAME = "FIXPIPEAPREQUANTFUSIONPASS";
std::vector<FusionPattern *> FixPipePreQuantPass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("fixpipeprequant");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  pattern->AddOpDesc(kPatternConv, kSupportFixpipeCubeTypeVec).SetOutput(kPatternConv);
  patterns.push_back(pattern);
  return patterns;
}

bool FixPipePreQuantPass::ReadConfig() {
  PlatFormInfos platform_infos;
  OptionalInfos optional_infos;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != SUCCESS) {
    FE_LOGW("Fail to get platform info without soc version.");
    return false;
  }
  m_fixpipe_map_.clear();
  m_units_.clear();
  config_relus_.clear();
  std::map<std::string, std::vector<std::string>> depends_units;
  FixpipeComm::ReadPlatFormConfig(false, m_units_, depends_units, m_fixpipe_map_);
  if ((std::find(m_units_.begin(), m_units_.end(), kRreConv) == m_units_.end()) ||
      (std::find(m_units_.begin(), m_units_.end(), kRreAct) == m_units_.end())) {
    return false;
  }
  auto actunit_nodes_info = m_fixpipe_map_[kRreAct];
  for (const auto &iter : actunit_nodes_info) {
    config_relus_.insert(iter.first);
  }
  return true;
}

Status FixPipePreQuantPass::JudgeQuantReluValue(const ge::NodePtr &dequant_node, const ge::NodePtr &relu_node,
                                                const ge::NodePtr &quant_node) const {
  if (!FixpipeComm::CheckConstValueData(dequant_node)) {
    return FAILED;
  }
  if (IsDumpableOp(quant_node->GetOpDesc())) {
    return FAILED;
  }
  float quant_scale = 0.0;
  float offset = 0;
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), ATTR_SCALE, quant_scale);
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), ATTR_OFFSET, offset);
  if (quant_scale < 0) {
    return FAILED;
  }
  if (relu_node->GetType() == LEAKY_RELU) {
    float attr_negative_slope_a = 0.0;
    (void)ge::AttrUtils::GetFloat(relu_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
    if (attr_negative_slope_a < 0) {
      return FAILED;
    }
  }
  if (relu_node->GetType() == kPRelu) {
    if (!FixpipeComm::CheckConstValueData(relu_node)) {
      return FAILED;
    }
  }
  if (relu_node->GetType() == RELU6) {
    if (quant_scale * kRelu6Value + offset < 0) {
      return FAILED;
    }
  }
  return SUCCESS;
}

void FixPipePreQuantPass::Pattern0ParseForRelu(const ge::NodePtr &dequant_node, const ge::NodePtr &relu_node,
                                               std::vector<ge::NodePtr> &reluquants) const {
  for (auto &node_next : relu_node->GetOutDataNodes()) {
    if (node_next == nullptr) {
      continue;
    }
    FE_LOGD("relu next node = quant node's name = %s type = %s",
            node_next->GetName().c_str(), node_next->GetType().c_str());
    if (node_next->GetType() != ASCEND_QUANT) {
      continue;
    }
    if (JudgeQuantReluValue(dequant_node, relu_node, node_next) != SUCCESS) {
      continue;
    }
    reluquants.push_back(node_next);
  }
}

Status FixPipePreQuantPass::Pattern0Parse(const ge::NodePtr &dequant_node, vector<ge::NodePtr> &quants,
                                          std::map<ge::NodePtr, vector<ge::NodePtr>> &relus) const {
  if (dequant_node->GetOutDataNodesSize() > static_cast<uint32_t>(kFixpipeNodeLimited)) {
    return FAILED;
  }
  std::shared_ptr<fe::FusionCycleDetector> cycle_detector = nullptr;
  FE_MAKE_SHARED(cycle_detector = std::make_shared<FusionCycleDetector>(), return FAILED);
  cycle_detector->Initialize(*dequant_node->GetOwnerComputeGraph());
  for (auto &node_ptr : dequant_node->GetOutDataNodes()) {
    if (node_ptr == nullptr) {
      continue;
    }
    auto next_node_type = node_ptr->GetType();
    FE_LOGD("dequant next node = quant node's name = %s type = %s",
            node_ptr->GetName().c_str(), next_node_type.c_str());
    if (kCandidateReluTypes.count(next_node_type) != 0 &&
        config_relus_.count(next_node_type) !=0) {
      std::vector<ge::NodePtr> reluquants;
      FE_LOGD("next node = quant node's name = %s type = %s",
              node_ptr->GetName().c_str(), next_node_type.c_str());
      if (FixpipeComm::CheckEltwiseCycleExist(node_ptr, cycle_detector)) {
        return FAILED;
      }
      FE_LOGD("after cycleexit next node = quant node's name = %s type = %s",
              node_ptr->GetName().c_str(), next_node_type.c_str());
      Pattern0ParseForRelu(dequant_node, node_ptr, reluquants);
      relus.emplace(make_pair(node_ptr, reluquants));
    } else if (next_node_type == ASCEND_QUANT) {
      if (IsDumpableOp(node_ptr->GetOpDesc())) {
        return FAILED;
      }
      quants.push_back(node_ptr);
    } else if (FixpipeComm::CheckEltwiseCycleExist(dequant_node, cycle_detector)) {
      return FAILED;
    }
  }
  return SUCCESS;
}

ge::NodePtr FixPipePreQuantPass::DealDequantInput(ge::OpDescPtr op_desc_tmp, ge::ComputeGraph &graph,
                                                  const ge::NodePtr &dequant, const ge::NodePtr &quant,
                                                  vector<ge::NodePtr> &new_nodes) const {
  float scale_tmp = 0.0f;
  (void)ge::AttrUtils::GetFloat(quant->GetOpDesc(), ATTR_SCALE, scale_tmp);
  float offset_a = 0.0f;
  (void)ge::AttrUtils::GetFloat(quant->GetOpDesc(), ATTR_OFFSET, offset_a);
  if (FixpipeComm::CheckPeerOutNode(dequant, 1) != SUCCESS) {
    return nullptr;
  }
  ge::OpDescPtr newopdesc = nullptr;
  std::string newop_name = "VectorMulScalar" + dequant->GetName() + "_" + std::to_string(GetAtomicId());
  FE_MAKE_SHARED(newopdesc = std::make_shared<ge::OpDesc>(newop_name, "VectorMulScalar"), return nullptr);
  (void)ge::AttrUtils::SetBool(newopdesc, "_is_single_op", true);
  ge::GeTensorDesc cur_tensor_desc = dequant->GetOpDesc()->MutableInputDesc(1)->Clone();
  cur_tensor_desc.SetDataType(ge::DT_FLOAT);
  cur_tensor_desc.SetOriginDataType(ge::DT_FLOAT);
  newopdesc->AddOutputDesc("y", cur_tensor_desc);
  newopdesc->AddInputDesc("x1", *(dequant->GetOpDesc()->MutableInputDesc(1)));
  (void)ge::AttrUtils::SetFloat(newopdesc, kAttrScale, static_cast<float>(scale_tmp));
  ge::NodePtr newopnode = graph.AddNode(newopdesc);
  op_desc_tmp->MutableInputDesc(1)->SetDataType(ge::DT_FLOAT);
  op_desc_tmp->MutableInputDesc(1)->SetOriginDataType(ge::DT_FLOAT);
  op_desc_tmp->MutableOutputDesc(0)->SetDataType(quant->GetOpDesc()->MutableOutputDesc(0)->GetDataType());
  op_desc_tmp->MutableOutputDesc(0)->SetOriginDataType(quant->GetOpDesc()->MutableOutputDesc(0)->GetDataType());
  op_desc_tmp->MutableOutputDesc(0)->SetShape(quant->GetOpDesc()->MutableOutputDesc(0)->MutableShape());
  FE_LOGD("scale = %f offset = %f", scale_tmp, offset_a);
  (void)ge::AttrUtils::SetFloat(op_desc_tmp, ATTR_OFFSET, offset_a);
  (void)ge::AttrUtils::SetFloat(op_desc_tmp, ATTR_SCALE, scale_tmp);
  auto enhanceddequantnode = graph.AddNode(op_desc_tmp);
  auto inputnode = dequant->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (!FixpipeComm::AddEdges(inputnode->GetOutDataAnchor(0), newopnode->GetInDataAnchor(0), inputnode, newopnode) ||
      !FixpipeComm::AddEdges(newopnode->GetOutDataAnchor(0), enhanceddequantnode->GetInDataAnchor(1),
                             newopnode, enhanceddequantnode)) {
    return nullptr;
  }
  new_nodes.push_back(newopnode);
  new_nodes.push_back(enhanceddequantnode);
  return enhanceddequantnode;
}

Status FixPipePreQuantPass::RelinkReluWithQuant(ge::NodePtr head_node, ge::NodePtr enhanceddequantnode,
                                                ge::NodePtr new_relu_node, ge::NodePtr relu_node,
                                                ge::NodePtr quant_node) const {
  if (!FixpipeComm::AddEdges(head_node->GetOutDataAnchor(0), enhanceddequantnode->GetInDataAnchor(0),
                             head_node, enhanceddequantnode) ||
      !FixpipeComm::AddEdges(enhanceddequantnode->GetOutDataAnchor(0), new_relu_node->GetInDataAnchor(0),
                             enhanceddequantnode, new_relu_node)) {
    return FAILED;
  }
  if (relu_node->GetType() == kPRelu) {
    if (!FixpipeComm::AddEdges(relu_node->GetInDataAnchor(1)->GetPeerOutAnchor(), new_relu_node->GetInDataAnchor(1),
                               relu_node, new_relu_node)) {
      return FAILED;
    }
    if (FixpipeComm::HasEdge(relu_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetOutControlAnchor(),
                             relu_node->GetInControlAnchor())) {
      if (!FixpipeComm::AddEdges(
          relu_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode()->GetOutControlAnchor(),
          new_relu_node->GetInControlAnchor(), relu_node, new_relu_node)) {
        return FAILED;
      }
    }
  }
  FixpipeComm::RemoveAnchor(relu_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
  FixpipeComm::RemoveAnchor(relu_node->GetOutControlAnchor(), quant_node->GetInControlAnchor());
  if (quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors().size() > 0) {
    FE_LOGI("The size of node is [%zu].", quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors().size());
    for (ge::InDataAnchorPtr &inAnchorPtr : quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      inAnchorPtr->UnlinkAll();
      FE_CHECK(ge::GraphUtils::AddEdge(new_relu_node->GetOutDataAnchor(0), inAnchorPtr) != SUCCESS,
               FE_LOGE("Add edge from fused node:%s's index to fusion node:%s's 1st index failed.",
                       quant_node->GetName().c_str(), new_relu_node->GetName().c_str()),
               return FAILED);
      FE_LOGD("Add edge from fused node:%s's 1st index to fusion node:%s's 1st ", quant_node->GetName().c_str(),
              new_relu_node->GetName().c_str());
    }
  }
  if (quant_node->GetOutControlAnchor()->GetPeerInControlAnchors().size() > 0) {
    FE_LOGI("The size of node is [%zu].", quant_node->GetOutControlAnchor()->GetPeerInControlAnchors().size());
    for (ge::InControlAnchorPtr &inAnchorPtr : quant_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
      inAnchorPtr->UnlinkAll();
      FE_CHECK(ge::GraphUtils::AddEdge(new_relu_node->GetOutControlAnchor(), inAnchorPtr) != SUCCESS,
               FE_LOGE("Add edge from fused node:%s's index to fusion node:%s's 1st index failed.",
                       quant_node->GetName().c_str(), new_relu_node->GetName().c_str()),
               return FAILED);
      FE_LOGD("Add edge from fused node:%s's 1st index to fusion node:%s's 1st ", quant_node->GetName().c_str(),
              new_relu_node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::RelinkDequantWithQuant(ge::NodePtr head_node, ge::NodePtr enhanceddequantnode,
                                                   ge::NodePtr dequant_node, ge::NodePtr quant_node) const {
  if (!FixpipeComm::AddEdges(head_node->GetOutDataAnchor(0), enhanceddequantnode->GetInDataAnchor(0),
                             head_node, enhanceddequantnode)) {
    return FAILED;
  }
  if (FixpipeComm::HasEdge(head_node->GetOutControlAnchor(), dequant_node->GetInControlAnchor())) {
    if (!FixpipeComm::AddEdges(head_node->GetOutControlAnchor(), enhanceddequantnode->GetInControlAnchor(),
                               head_node, enhanceddequantnode)) {
      return FAILED;
    }
  }
  FixpipeComm::RemoveAnchor(dequant_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
  FixpipeComm::RemoveAnchor(dequant_node->GetOutControlAnchor(), quant_node->GetInControlAnchor());
  if (quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors().size() > 0) {
    FE_LOGI("The size of node is [%zu].", quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors().size());
    for (ge::InDataAnchorPtr &inAnchorPtr : quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      inAnchorPtr->UnlinkAll();
      FE_CHECK(ge::GraphUtils::AddEdge(enhanceddequantnode->GetOutDataAnchor(0), inAnchorPtr) != SUCCESS,
               FE_LOGE("Add edge from fused node: %s's index to fusion "
                       "node:%s's 1st index failed.",
                       quant_node->GetName().c_str(), enhanceddequantnode->GetName().c_str()),
               return FAILED);
      FE_LOGD("Add edge from fused node: %s's index to fusion node: %s's 1st", quant_node->GetName().c_str(),
              enhanceddequantnode->GetName().c_str());
    }
  }
  if (quant_node->GetOutControlAnchor()->GetPeerInControlAnchors().size() > 0) {
    FE_LOGI("The size of node is [%zu].", quant_node->GetOutControlAnchor()->GetPeerInControlAnchors().size());
    for (ge::InControlAnchorPtr &inAnchorPtr : quant_node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
      inAnchorPtr->UnlinkAll();
      FE_CHECK(ge::GraphUtils::AddEdge(enhanceddequantnode->GetOutControlAnchor(), inAnchorPtr) != SUCCESS,
               FE_LOGE("Add edge from fused node: %s's index to fusion "
                       "node:%s's 1st index failed.",
                       quant_node->GetName().c_str(), enhanceddequantnode->GetName().c_str()),
               return FAILED);
      FE_LOGD("Add edge from fused node: %s's index to fusion node: %s's 1st", quant_node->GetName().c_str(),
              enhanceddequantnode->GetName().c_str());
    }
  }
  return SUCCESS;
}

const std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> &FixPipePreQuantPass::GetFixPipeMap()
      const {
  return m_fixpipe_map_;
}

void FixPipePreQuantPass::RecordFusionAttr(std::vector<ge::NodePtr> &original_nodes, ge::NodePtr &new_node) {
  GraphPassUtil::OriginOpAttrsVec node_vec;
  for (auto &node : original_nodes) {
    node_vec.emplace_back();
    node_vec.back().emplace_back(node->GetName());
    node_vec.back().emplace_back(node->GetType());
  }
  std::vector<ge::NodePtr> fusion_nodes;
  fusion_nodes.push_back(new_node);
  (void)SetDataDumpAttr(original_nodes, fusion_nodes);
  GraphPassUtil::RecordOriginalOpAttrs(original_nodes, new_node->GetOpDesc(), FIXPIPE_PRE_QUANT_PASS_NAME, node_vec);
  GraphPassUtil::StoreAndUpdataOriginFusionPassName(new_node->GetOpDesc(), original_nodes, FIXPIPE_PRE_QUANT_PASS_NAME);
}

Status FixPipePreQuantPass::DealDequant(ge::NodePtr head_node, ge::ComputeGraph &graph, ge::NodePtr dequant_node,
                                        vector<ge::NodePtr> &quants, std::map<ge::NodePtr, vector<ge::NodePtr>> &relus,
                                        vector<ge::NodePtr> &dequants, vector<ge::NodePtr> &new_nodes) {
  ge::OpDescPtr fuzedesc = dequant_node->GetOpDesc();
  uint32_t i = 0;
  bool need_judge = true;
  for (auto &quant_node : quants) {
    ge::OpDescPtr op_desc_tmp = ge::AttrUtils::CloneOpDesc(fuzedesc);
    if (op_desc_tmp == nullptr) {
      return FAILED;
    }
    op_desc_tmp->SetName(fuzedesc->GetName() + "_requant_" + std::to_string(i++));
    (void)ge::AttrUtils::SetBool(op_desc_tmp, kAttrNeedJudgeDtype, need_judge);
    ge::NodePtr enhanceddequantnode = DealDequantInput(op_desc_tmp, graph, dequant_node, quant_node, new_nodes);
    if (enhanceddequantnode == nullptr) {
      return FAILED;
    }
    RecordOutputAnchorMap(quant_node);
    RelinkDequantWithQuant(head_node, enhanceddequantnode, dequant_node, quant_node);
    std::vector<ge::NodePtr> original_nodes;
    original_nodes.push_back(dequant_node);
    original_nodes.push_back(quant_node);
    RecordFusionAttr(original_nodes, enhanceddequantnode);
    dequants.push_back(enhanceddequantnode);
  }
  for (auto iter = relus.begin(); iter != relus.end(); iter++) {
    ge::NodePtr relu_node = iter->first;
    std::vector<ge::NodePtr> &quantnodes = iter->second;
    for (auto &quant_node : quantnodes) {
      ge::OpDescPtr op_desc_tmp = ge::AttrUtils::CloneOpDesc(fuzedesc);
      if (op_desc_tmp == nullptr) {
        return FAILED;
      }
      op_desc_tmp->SetName(fuzedesc->GetName() + "_requant_" + std::to_string(i++));
      (void)ge::AttrUtils::SetBool(op_desc_tmp, kAttrNeedJudgeDtype, need_judge);
      ge::OpDescPtr op_relu_desc_tmp = ge::AttrUtils::CloneOpDesc(relu_node->GetOpDesc());
      if (op_relu_desc_tmp == nullptr) {
        return FAILED;
      }
      op_relu_desc_tmp->SetName(relu_node->GetName() + "_requant_" + std::to_string(i++));
      (void)ge::AttrUtils::SetBool(op_relu_desc_tmp, kAttrNeedJudgeDtype, need_judge);
      op_relu_desc_tmp->MutableOutputDesc(0)->SetDataType(quant_node->GetOpDesc()->MutableOutputDesc(0)->GetDataType());
      op_relu_desc_tmp->MutableOutputDesc(0)->SetOriginDataType(
          quant_node->GetOpDesc()->MutableOutputDesc(0)->GetDataType());
      op_relu_desc_tmp->MutableOutputDesc(0)->SetShape(quant_node->GetOpDesc()->MutableOutputDesc(0)->MutableShape());
      ge::NodePtr enhanceddequantnode = DealDequantInput(op_desc_tmp, graph, dequant_node, quant_node, new_nodes);
      if (enhanceddequantnode == nullptr) {
        return FAILED;
      }
      ge::NodePtr new_relunode = graph.AddNode(op_relu_desc_tmp);
      RecordOutputAnchorMap(relu_node);
      RecordOutputAnchorMap(quant_node);
      RelinkReluWithQuant(head_node, enhanceddequantnode, new_relunode, relu_node, quant_node);
      new_nodes.push_back(new_relunode);
      std::vector<ge::NodePtr> original_nodes;
      original_nodes.push_back(dequant_node);
      original_nodes.push_back(relu_node);
      original_nodes.push_back(quant_node);
      RecordFusionAttr(original_nodes, enhanceddequantnode);
      dequants.push_back(enhanceddequantnode);
    }
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::DeleteNode(ge::NodePtr todeletenode) const {
  if (ge::GraphUtils::IsolateNode(todeletenode, {}) != SUCCESS) {
    return FAILED;
  }
  if (ge::GraphUtils::RemoveNodeWithoutRelink(todeletenode->GetOwnerComputeGraph(), todeletenode) != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::DealQuant(vector<ge::NodePtr> &quant_nodes) const {
  if (quant_nodes.empty()) {
    FE_LOGD("quant_nodes is empty");
    return SUCCESS;
  }
  for (auto &quant : quant_nodes) {
    if (DeleteNode(quant) != SUCCESS) {
      return FAILED;
    }
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::DealRelus(ge::NodePtr &dequant_node,
                                      std::map<ge::NodePtr, vector<ge::NodePtr>> &relus) const {
  for (auto iter = relus.begin(); iter != relus.end(); iter++) {
    ge::NodePtr relu_node = iter->first;
    std::vector<ge::NodePtr> &quantnodes = iter->second;
    if (relu_node->GetOutDataNodesSize() == 0) {
      FixpipeComm::RemoveAnchor(dequant_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
      FixpipeComm::RemoveAnchor(dequant_node->GetOutControlAnchor(), relu_node->GetInControlAnchor());
    }
    for (auto &quant : quantnodes) {
      if (DeleteNode(quant) != SUCCESS) {
        return FAILED;
      }
    }
    if (relu_node->GetOutDataNodesSize() == 0) {
      if (DeleteNode(relu_node) != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::DeleteDequant(ge::NodePtr dequant_node) const {
  if (dequant_node->GetOutDataNodesSize() == 0) {
    if (DeleteNode(dequant_node) != SUCCESS) {
      return FAILED;
    }
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::ReDequantProcess(ge::NodePtr head_node, ge::ComputeGraph &graph, ge::NodePtr dequant_node,
                                             vector<ge::NodePtr> &quants,
                                             std::map<ge::NodePtr, vector<ge::NodePtr>> &relus,
                                             vector<ge::NodePtr> &new_nodes) {
  Status ret;
  FE_LOGD("Start to do general requant fusion pass.");
  std::vector<ge::NodePtr> dequants;
  ret = DealDequant(head_node, graph, dequant_node, quants, relus, dequants, new_nodes);
  if (ret != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][fixpipeprequant][ReqntPcs] deal dequant nodes failed");
    return FAILED;
  }

  ret = DealRelus(dequant_node, relus);
  if (ret != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][fixpipeprequant][ReqntPcs] deal relu nodes failed");
    return FAILED;
  }
  (void)DeleteDequant(dequant_node);
  ret = DealQuant(quants);
  if (ret != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][fixpipeprequant][ReqntPcs] deal quant nodes failed");
    return FAILED;
  }
  return SUCCESS;
}

static bool CheckQuantsAndrelusSize(const ge::NodePtr dequant_node, const vector<ge::NodePtr> &quants,
                                    const std::map<ge::NodePtr, vector<ge::NodePtr>> &relus) {
  auto quants_size = quants.size();
  auto relus_size = relus.size();
  if (quants_size == 0 && relus_size == 0) {
    FE_LOGD("quants and relus all empty");
    return false;
  }
  if (quants_size +  relus_size > 1) {
    FE_LOGD("quants size = %zu reluquant size = %zu", quants_size, relus_size);
    return false;
  }
  auto dequant_outnode_size = dequant_node->GetOutAllNodes().size();
  if (quants_size == 1) {
    if (dequant_outnode_size != 1) {
      FE_LOGD("quants size = 1 dequant_node->GetOutAllNodes = %zu",
              dequant_outnode_size);
      return false;
    }
    FE_LOGD("quants size = 1 dequant_node->GetOutAllNodes = 1");
    return true;
  }
  if (relus_size == 1) {
    if (dequant_outnode_size != 1) {
      FE_LOGD("relus size = 1 dequant_node->GetOutAllNodes = %zu",
              dequant_outnode_size);
      return false;
    }
    for (const auto &iter : relus) {
      if (iter.first->GetOutAllNodes().size() != 1) {
        FE_LOGD("relus size = 1 relu[0]->GetOutAllNodes = %zu",
                iter.first->GetOutAllNodes().size());
        return false;
      }
      if (iter.second.size() != 1) {
        FE_LOGD("relus size = 1 relu[0]->quants = %zu",
                iter.second.size());
        return false;
      }
    }
  }
  return true;
}

bool FixPipePreQuantPass::JudgeMultiOutNode(ge::NodePtr head_node, ge::NodePtr dequant_node,
                                            const vector<ge::NodePtr> &quants,
                                            const std::map<ge::NodePtr, vector<ge::NodePtr>> &relus) const {
  ge::OpDescPtr head_desc = head_node->GetOpDesc();
  if (head_desc == nullptr) {
    FE_LOGD("Head node opdesc is nullptr");
    return false;
  }

  for (auto iter = relus.begin(); iter != relus.end(); ++iter) {
    ge::NodePtr relu_node = iter->first;
    const std::vector<ge::NodePtr> &relu_quant_nodes = iter->second;
    if ((relu_node->GetOutDataNodesSize() > MULTI_OUT_RELU_LIMIT) && (relu_quant_nodes.size() > 1)) {
      FE_LOGD("Relu[%s:%s] GetOutDataNodesSize[%u], relu_quant_nodes size[%zu], can't fusion",
        relu_node->GetNamePtr(), relu_node->GetTypePtr(), relu_node->GetOutDataNodesSize(), relu_quant_nodes.size());
      return false;
    }
  }

  if (FixpipeComm::CheckFixpipeAbilityAttr(head_desc, FixpipeAbilityType::SupportMultipleOutput)) {
    FE_LOGD("Conv2d head canne have multioutput");
    return true;
  }
  return CheckQuantsAndrelusSize(dequant_node, quants, relus);
}

Status FixPipePreQuantPass::HandlePattern0(ge::NodePtr head_node, ge::ComputeGraph &graph,
                                           ge::NodePtr dequant_node, vector<ge::NodePtr> &new_nodes) {
  vector<ge::NodePtr> quants;
  std::map<ge::NodePtr, vector<ge::NodePtr>> relus;
  if (Pattern0Parse(dequant_node, quants, relus) != SUCCESS) {
    FE_LOGD("Do not need do requant pattern0 here, dequant name [%s]", dequant_node->GetName().c_str());
    return NOT_CHANGED;
  }
  if (!JudgeMultiOutNode(head_node, dequant_node, quants, relus)) {
    FE_LOGD("Node[%s, %s]: quants size = %zu, reluquant size = %zu",
            head_node->GetName().c_str(), head_node->GetType().c_str(), quants.size(), relus.size());
    return NOT_CHANGED;
  }
  Status ret = ReDequantProcess(head_node, graph, dequant_node, quants, relus, new_nodes);
  if (ret != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][fixpipeprequant][HdlPtn0] requant fusion pass fail, dequant node [%s].",
                    dequant_node->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::FusionImpl(ge::NodePtr head_node, ge::ComputeGraph &graph,
                                       std::vector<ge::NodePtr> &new_nodes) {
  (void)new_nodes;
  ge::NodePtr merge_node = FixpipeComm::GetMergeNodeByCube(head_node);
  if (merge_node != nullptr) {
    head_node = merge_node;
    FE_LOGD("Head node has replaced with merge node[%s, %s].", head_node->GetName().c_str(),
          head_node->GetType().c_str());
  }
  std::vector<ge::NodePtr> tmp_nodes;
  for (auto node_output : head_node->GetOutAllNodes()) {
    if (node_output->GetType() != ASCEND_DEQUANT) {
      continue;
    }
    if (HandlePattern0(head_node, graph, node_output, tmp_nodes) == FAILED) {
      return FAILED;
    }
  }
  if (tmp_nodes.empty()) {
    return NOT_CHANGED;
  }
  return SUCCESS;
}

Status FixPipePreQuantPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) {
  if (!ReadConfig()) {
    return NOT_CHANGED;
  }
  ge::NodePtr conv_node = GetNodeFromMapping(kPatternConv, mapping);
  FE_CHECK_NOTNULL(conv_node);
  ClearOutputAnchorMap();
  return FusionImpl(conv_node, graph, new_nodes);
}
REG_PASS(FIXPIPE_PRE_QUANT_PASS_NAME, SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         FixPipePreQuantPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe
