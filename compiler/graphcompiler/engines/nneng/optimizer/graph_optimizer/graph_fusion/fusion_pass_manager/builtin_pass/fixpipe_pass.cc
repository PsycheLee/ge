/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fixpipe_pass.h"
#include <memory>
#include <sstream>
#include <initializer_list>
#include "common/aicore_util_constants.h"
#include "common/configuration.h"
#include "common/op_info_common.h"
#include "common/string_utils.h"
#include "platform/platform_info.h"
#include "common/platform_utils.h"
#include "common/fe_utils.h"
#include "common/fe_type_utils.h"
#include "fixpipe_common.h"
#include "common/scope_allocator.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "register/graph_optimizer/fusion_common/graph_pass_util.h"
namespace fe {
const string FIXPIPE_PASS_NAME = "FIXPIPEFUSIONPASS";
constexpr uint32_t FIXPIPE_INPUT_2_INDEX = 2;
constexpr uint32_t FIXPIPE_INPUT_3_INDEX = 3;
constexpr uint32_t FIXPIPE_INPUT_4_INDEX = 4;
constexpr uint32_t FIXPIPE_INPUT_5_INDEX = 5;
constexpr uint32_t FIXPIPE_INPUT_6_INDEX = 6;
constexpr uint32_t FIXPIPE_INPUT_7_INDEX = 7;
constexpr uint32_t FIXPIPE_INPUT_8_INDEX = 8;
constexpr uint32_t FIXPIPE_INPUT_9_INDEX = 9;
constexpr uint32_t ELTWISE_SUB_TYPE = 2;
constexpr uint32_t ELTWISE_ADD_TYPE = 1;
constexpr uint32_t INSERTWOINDEX = 2;
constexpr uint32_t NODECANTACCES = 2;
constexpr uint32_t ELTWISEOPSUBSTRINDEX = 3;
constexpr uint32_t TWOINPUTSIZE =  2U;
const std::string FIXPIPE_TMP_PRE_PASS_NODE = "_fixpipe_tmp_pre_pass_node";
constexpr uint32_t PROBE_DEPTH_MAX = 5;
bool FixPipePass::ReadConfig(const bool &skip_trans) {
  FE_LOGD("Begin to read config.");
  PlatFormInfos platform_infos;
  OptionalInfos optional_infos;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != SUCCESS) {
    FE_LOGW("Fail to get platform info without soc version.");
    return false;
  }
  std::vector<CONFIGDTYPE> cubeconfigtype;
  std::map<std::string, std::vector<CONFIGDTYPE>> cubmap;
  const std::lock_guard<std::mutex> lock(mutex_);
  for (auto &iter : CUBE_OP_TYPE_VEC) {
    cubmap.emplace(make_pair(iter, cubeconfigtype));
  }
  if (skip_trans) {
    cubmap.emplace(TRANSDATA, cubeconfigtype);
  }
  FixPipeUnit cube_ops(CUBEUNIT, cubmap);
  m_idxtonodetypes_.push_back(cube_ops);
  unitmapindex_.emplace(make_pair(CUBEUNIT, 0));
  uint32_t index = 1;
  std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> fixpipe_map;
  std::vector<std::string> unit_list;
  std::map<std::string, std::vector<std::string>> depends_units;
  ReadPlatFormConfig(skip_trans, unit_list, depends_units, fixpipe_map);
  if (unit_list.empty()) {
    return false;
  }
  for (auto &iter : unit_list) {
    FixPipeUnit unitops(iter, fixpipe_map[iter]);
    unitmapindex_.emplace(make_pair(iter, index));
    index++;
    FE_LOGD("unit name = %s", iter.c_str());
    for (auto &depends : depends_units[iter]) {
      FE_LOGD("depends = %s", depends.c_str());
    }
    unitops.SetDependUnits(depends_units[iter]);
    m_idxtonodetypes_.push_back(unitops);
  }
  for (auto &unit : m_idxtonodetypes_) {
    const std::vector<std::string> depend_unitsname = unit.GetDependsUnits();
    if (depend_unitsname.empty()) {
      continue;
    }
    std::vector<uint32_t> depend_unitindex;
    for (auto &unitname : depend_unitsname) {
      FE_LOGD("match unit name = %s index = [%u] GetName() = %s ", unit.GetName().c_str(), unitmapindex_[unitname],
              unitname.c_str());
      depend_unitindex.push_back(unitmapindex_[unitname]);
    }
    unit.SetDependUnitsIndex(depend_unitindex);
  }
  return true;
}

std::vector<FusionPattern *> FixPipePass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("fixpipe");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  const std::lock_guard<std::mutex> lock(mutex_);
  pattern->AddOpDesc(PATTERN_CONV, CUBE_OP_TYPE_VEC).SetOutput(PATTERN_CONV);
  patterns.push_back(pattern);
  return patterns;
}

bool FixPipePass::IsConfictWithSkipConfig(const FixPipePassInfo &cur_pass, const uint32_t &ret_index) const {
  std::vector<uint32_t> cur_index;
  for (auto &index : cur_pass.m_opnodes) {
    FE_LOGD("cur_index = %u", index.GetBelongUnitIndex());
    cur_index.push_back(index.GetBelongUnitIndex());
  }
  return IsConfictWithSkipConfig(cur_index, ret_index);
}

bool FixPipePass::IsConfictWithSkipConfig(const std::vector<uint32_t> &index, const uint32_t &ret_index) const {
  std::vector<uint32_t> depend_indexs = m_idxtonodetypes_[ret_index].GetDependsUnitsIndex();
  FE_LOGD("ret_index = %u", ret_index);
  for (auto &depend_index : depend_indexs) {
    if (std::find(index.begin(), index.end(), depend_index) == index.end()) {
      FE_LOGD("depend_index isn't = %u", depend_index);
      return false;
    }
  }
  return true;
}

bool FixPipePass::IsConfictWithSkipConfig(std::stack<uint32_t> index, const uint32_t &ret_index) const {
  std::vector<uint32_t> cur_index;
  while (!index.empty()) {
    auto node = index.top();
    FE_LOGD("cur_index =  = %d", node);
    cur_index.push_back(static_cast<uint32_t>(node));
    index.pop();
  }
  return IsConfictWithSkipConfig(cur_index, ret_index);
}

bool FixPipePass::JudgeCachePass(const FixPipeNodeInfo &node, stack<uint32_t> &index, uint32_t &ret_index) const {
  uint32_t cur_index;
  FE_LOGD("JudgeCachePass start node name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  if (index.empty()) {
    cur_index = 0;
  } else {
    cur_index = index.top();
  }
  FE_LOGD("JudgeCachePass  cur_index= %d", cur_index);
  bool find_flag = false;
  if (index.empty() && node.GetIsHeadNode() && IsCubeOpType(node.GetNode()) != 0) {
    ret_index = 0;
    FE_LOGD("JudgeCachePass is headcubenode node = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return true;
  }
  for (size_t i = cur_index + 1; i < m_idxtonodetypes_.size(); i++) {
    find_flag = GetNodeIndex(node, static_cast<uint32_t>(i));
    if (find_flag) {
      ret_index = i;
      break;
    }
  }
  if (!find_flag) {
    return false;
  }
  FE_LOGD("JudgeCachePass node can fixpipe name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  return IsConfictWithSkipConfig(index, ret_index);
}

bool FixPipePass::GetNodeIndex(const FixPipeNodeInfo &node, const uint32_t &index) const {
  for (auto &nodetype : m_idxtonodetypes_[index].GetNode()) {
    std::string node_type;
    if (node.GetNode()->GetType() == ELTWISE) {
      node_type = GetEltWiseType(node);
    } else {
      node_type = node.GetNode()->GetType();
    }
    if (nodetype.first == node_type) {
      FE_LOGD("GetNodeIndex node is name = %s type = %s index= %u", node.GetNode()->GetName().c_str(),
              node.GetNode()->GetType().c_str(), index);
      return true;
    }
  }
  return false;
}

bool FixPipePass::PreCachePass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const {
  std::vector<ge::NodePtr> fixpipe_nodes;
  for (const auto &item : cur_pass.m_opnodes) {
    fixpipe_nodes.emplace_back(item.GetNode());
  }
  fixpipe_nodes.emplace_back(node.GetNode());
  std::vector<std::vector<ge::NodePtr>> cycle_nodes;
  cycle_nodes.emplace_back(fixpipe_nodes);
  if (cycle_detector_->HasDetectedCycle(cycle_nodes)) {
    return false;
  }
  if (FiltrNodeStrategy(node) != SUCCESS) {
    return false;
  }
  if (!CheckIsInVector(cur_pass.m_opnodes)) {
    return false;
  }
  Status ret = FiltrNodeStrategyForQuant(node, cur_pass.m_opnodes[cur_pass.m_opnodes.size() - 1]);
  if (ret != SUCCESS) {
    FE_LOGD("PreCachePass post relu+quant node can't be fixpipe name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  bool find_flag = false;
  uint32_t ret_index = 0;
  if (!cur_pass.m_opnodes.empty()) {
    for (uint32_t i = cur_pass.unit_index + 1; i < static_cast<uint32_t>(m_idxtonodetypes_.size()); i++) {
      find_flag = GetNodeIndex(node, i);
      if (find_flag) {
        ret_index = i;
        break;
      }
    }
  }
  if (!find_flag) {
    return false;
  }
  return IsConfictWithSkipConfig(cur_pass, ret_index);
}

bool FixPipePass::PreMatchAcorrdingToPass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const {
  bool not_support_fixpipe_node = false;
  ge::AttrUtils::GetBool(node.GetNode()->GetOpDesc(), kNotSupportFixpipeFusion, not_support_fixpipe_node);
  if (not_support_fixpipe_node) {
    return false;
  }
  if (!IsInWhitelist(node)) {
    FE_LOGD("node isn't IsInWhitelist name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  if (!node.GetIsHeadNode() && IsCubeOpType(node.GetNode()) != 0) {
    FE_LOGD("node isnt headcube name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  if (!PreCachePass(cur_pass, node)) {
    FE_LOGD("node isn't PreCachePass name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return false;
  }
  FE_LOGD("node isn' name = %s type = %s", node.GetNode()->GetName().c_str(), node.GetNode()->GetType().c_str());
  return true;
}

bool FixPipePass::NeedToCutPass(FixPipePassInfo &m_pass) const {
  if (m_pass.m_opnodes.size() == 1) {
    FE_LOGD("only has headnode");
    return true;
  }
  FixPipeNodeInfo node = m_pass.m_opnodes[m_pass.m_opnodes.size() - 1];
  ge::Node::Vistor<ge::NodePtr> out_nodes = node.GetNode()->GetOutDataNodes();
  if (out_nodes.empty()) {
    FE_LOGD("GetOutDataNodes.empty");
    m_pass.m_flag = 2;  // m_flag = 2 DONT NEED, 1NEED, 0 UNKOWN
    return false;
  }
  std::string cube_type = GetMergeInputNodeType(m_pass.m_opnodes[0].GetNode());
  if (cube_type == CONV2D_TRANSPOSED && m_pass.m_opnodes[0].GetNode()->GetOutDataNodes().size() > 1) {
    if (m_pass.m_opnodes[1].GetNode()->GetType() == ASCENDQUANT ||
        m_pass.m_opnodes[1].GetNode()->GetType() == ASCENDDEQUANT) {
      FE_LOGD("Headnode is CONV2D_TRANSPOSED and second node is ASCENDQUANT or ASCENDDEQUANT, dont need to cut");
      m_pass.m_flag = 2;
      return false;
    }
    if (m_pass.m_opnodes[1].GetNode()->GetType() != ASCENDQUANT  &&
        m_pass.m_opnodes[1].GetNode()->GetType() != ASCENDDEQUANT) {
      FE_LOGD("Headnode is CONV2D_TRANSPOSED but second node is not ASCENDQUANT or ASCENDDEQUANT, need to cut");
      m_pass.m_flag = 1;
      return true;
    }
  }
  if (cube_type != CONV2D && out_nodes.size() > 1) {
    m_pass.m_flag = 2;  // m_flag = 2 DONT NEED, 1NEED, 0 UNKOWN
    return false;
  }
  for (auto &out_node : out_nodes) {
    FixPipeNodeInfo grandnode(out_node);
    if (!PreMatchAcorrdingToPass(m_pass, grandnode)) {
      FE_LOGD("Has a can't fixpipe outputnode name = %s type = %s", grandnode.GetNode()->GetName().c_str(),
              grandnode.GetNode()->GetType().c_str());
      m_pass.m_flag = 2;  // m_flag = 2 DONT NEED, 1NEED, 0 UNKOWN
      return false;
    }
  }
  FE_LOGD(" needto cut, passid = %d", m_pass.pass_index);
  m_pass.m_flag = 1;  // m_flag = 2 DONT NEED, 1NEED, 0 UNKOWN
  return true;
}

std::string FixPipePass::GetEltWiseType(const FixPipeNodeInfo &node) const {
  uint32_t real_eltwisetype = 0;
  if (ge::AttrUtils::GetInt(node.GetNode()->GetOpDesc(), ATTR_ELTWISEMODE, real_eltwisetype)) {
    if (real_eltwisetype == ELTWISE_ADD_TYPE) {
      return ADD;
    }
    if (real_eltwisetype == ELTWISE_SUB_TYPE) {
      return SUB;
    }
  }
  return ELTWISE;
}

bool FixPipePass::IsInWhitelist(const FixPipeNodeInfo &node) const {
  for (auto &unit : m_idxtonodetypes_) {
    for (auto &nodes : unit.GetNode()) {
      std::string node_type;
      if (node.GetNode()->GetType() == ELTWISE) {
        node_type = GetEltWiseType(node);
      } else {
        node_type = node.GetNode()->GetType();
      }
      if (nodes.first == node_type) {
        FE_LOGD("Node isinwhitelist name = %s type = %s", node.GetNode()->GetName().c_str(), node_type.c_str());
        return true;
      }
    }
  }
  return false;
}
template <typename... Args>
void FixPipePass::PrintNodeFilterReason(const FixPipeNodeInfo &node, const Args &...args) const {
  std::stringstream ss;
  (void)std::initializer_list<int>{(ss << args, 0)...};
  ss.flush();
  FE_LOGD("node[%s:%s] in fixpipe pass filter by %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str(), ss.str().c_str());
}
// extrafilterforhardware
Status FixPipePass::FiltrNodeStrategy(const FixPipeNodeInfo &node) const {
  bool fake_cube = false;
  (void)ge::AttrUtils::GetBool(node.GetNode()->GetOpDesc(), kAttrFakeCubeNode, fake_cube);
  if (node.GetNode()->GetType() == TRANSDATA && !fake_cube) {
    return FiltrNodeStrategyForTransData(node);
  }
  if (node.GetNode()->GetType() == ADD || node.GetNode()->GetType() == SUB || node.GetNode()->GetType() == ELTWISE) {
    return FiltrNodeStrategyForEltWise(node);
  }
  if (node.GetNode()->GetType() == PRELU || node.GetNode()->GetType() == LEAKYRELU
     || node.GetNode()->GetType() == RELU6) {
    return FiltrNodeStrategyForRelu(node);
  }
  if (node.GetNode()->GetType() == CAST) {
    return FiltrNodeStrategyForCast(node);
  }
  return SUCCESS;
}

Status FixPipePass::FiltrNodeStrategyForQuant(const FixPipeNodeInfo &cur_node, const FixPipeNodeInfo &prenode) const {
  if (cur_node.GetNode() != nullptr) {
    if (cur_node.GetNode()->GetType() != ASCEND_QUANT) {
      return SUCCESS;
    }
    if (IsDumpableOp(cur_node.GetNode()->GetOpDesc())) {
      FE_LOGD("Node[%s, %s] is dump able, can not be fused.",
              cur_node.GetNode()->GetNamePtr(), cur_node.GetNode()->GetTypePtr());
      return SUCCESS;
    }
    if (prenode.GetNode() == nullptr) {
      return SUCCESS;
    }
    if (prenode.GetBelongUnitType() != POSTACTUNIT) {
      return SUCCESS;
    }
  }
  float scale = 0.0;
  (void)ge::AttrUtils::GetFloat(cur_node.GetNode()->GetOpDesc(), ATTR_SCALE, scale);
  float offset = 0.0;
  (void)ge::AttrUtils::GetFloat(cur_node.GetNode()->GetOpDesc(), ATTR_OFFSET, offset);
  if (scale < 0) {
    return FAILED;
  }
  if (prenode.GetNode()->GetType() == LEAKY_RELU) {
    float attr_negative_slope_a = 0.0;
    (void)ge::AttrUtils::GetFloat(prenode.GetNode()->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
    if (attr_negative_slope_a < 0) {
      return FAILED;
    }
  }
  if (prenode.GetNode()->GetType() == PRELU) {
    if (!JudgeConstValue(prenode.GetNode())) {
      return FAILED;
    }
  }
  if (prenode.GetNode()->GetType() == RELU6) {
    if (scale * relu6_value + offset < 0) {
      return FAILED;
    }
  }
  return SUCCESS;
}

Status FixPipePass::FiltrNodeStrategyForRelu(const FixPipeNodeInfo &node) const {
  if (node.GetNode()->GetOpDesc()->MutableInputDesc(0) == nullptr) {
    PrintNodeFilterReason(node, "input 0 is empty");
    return FAILED;
  }
  if (node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType() == ge::DT_FLOAT16 ||
      node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType() == ge::DT_INT8) {
    return SUCCESS;
  }
  PrintNodeFilterReason(node, "input data type is not fp16 or int8, cur input datatype is ",
                        GetStrByDataTypeVec({node.GetNode()->GetOpDesc()->MutableInputDesc(0)->GetDataType()}));
  return FAILED;
}

Status FixPipePass::FiltrNodeStrategyForCast(const FixPipeNodeInfo &node) const {
  auto input_desc = node.GetNode()->GetOpDesc()->MutableInputDesc(0);
  auto output_desc = node.GetNode()->GetOpDesc()->MutableOutputDesc(0);
  if (input_desc == nullptr || output_desc == nullptr) {
    PrintNodeFilterReason(node, "input or output is null");
    return FAILED;
  }
  if (input_desc->GetDataType() != ge::DT_FLOAT) {
    PrintNodeFilterReason(node, "input dtype is not fp32, cur dtype is ",
                          GetStrByDataTypeVec({input_desc->GetDataType()}));
    return FAILED;
  }
  auto out_data_type = output_desc->GetDataType();
  if (out_data_type != ge::DT_BF16 && out_data_type != ge::DT_FLOAT16) {
    PrintNodeFilterReason(node, "output dtype is not bf16 or fp16, output dtype is ",
                          GetStrByDataTypeVec({out_data_type}));
    return FAILED;
  }
  if (node.GetCubeNode() != nullptr && IsCubeAtomicWrite(node.GetCubeNode()->GetOpDesc())) {
    PrintNodeFilterReason(node, "Cube node has using atomic write.");
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipePass::FiltrNodeStrategyForTransData(const FixPipeNodeInfo &node) const {
  auto input_desc = node.GetNode()->GetOpDesc()->MutableInputDesc(0);
  if (input_desc == nullptr) {
    PrintNodeFilterReason(node, "input is empty");
    return FAILED;
  }
  auto output_desc = node.GetNode()->GetOpDesc()->MutableOutputDesc(0);
  if (output_desc == nullptr) {
    PrintNodeFilterReason(node, "output is empty");
    return FAILED;
  }
  auto input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_desc->GetFormat()));
  auto output_format = static_cast<ge::Format>(ge::GetPrimaryFormat(output_desc->GetFormat()));
  if (input_format == ge::FORMAT_FRACTAL_NZ && output_format == ge::FORMAT_ND) {
    return SUCCESS;
  }
  if (input_format == ge::FORMAT_NC1HWC0 && output_format == ge::FORMAT_NHWC) {
    return SUCCESS;
  }
  if (input_format == ge::FORMAT_NDC1HWC0 && output_format == ge::FORMAT_NDHWC) {
    return SUCCESS;
  }
  PrintNodeFilterReason(node,
                        "only support input:output format is [FRACTAL_NZ:FORMAT_ND, NC1HWC0:NHWC, NDC1HWC0, NDHWC]");
  return FAILED;
}

Status FixPipePass::CheckEltWiseShapeIsSame(
    const FixPipeNodeInfo &node, const ge::GeTensorDescPtr &input_desc0, const ge::GeTensorDescPtr &input_desc1) const
{
  // attr check
  uint64_t fixpipe_support_attr = 0UL;
  auto op_desc = node.GetNode()->GetOpDesc();
  (void)ge::AttrUtils::GetInt(op_desc, kSupportFixPipeAbility, fixpipe_support_attr);
  FE_LOGD("node %s support_fixpipe_ability is 0x%lx", node.GetNode()->GetNamePtr(), fixpipe_support_attr);
  if ((fixpipe_support_attr & SUPPORT_POST_ELEMWISE_BROADCAST) == SUPPORT_POST_ELEMWISE_BROADCAST) {
    return SUCCESS;
  }

  if (!(input_desc0->GetShape() == input_desc1->GetShape())) {
    PrintNodeFilterReason(node, "input1 or input2 shape is not same, ", "input0 is ",
                          input_desc0->GetShape().ToString(), "input1 is ", input_desc1->GetShape().ToString());
    return FAILED;
  }
  if (!(input_desc0->GetOriginShape() == input_desc1->GetOriginShape())) {
    PrintNodeFilterReason(node, "input1 or input2 origin shape is not same, ", "input0 is ",
                          input_desc0->GetOriginShape().ToString(), "input1 is ",
                          input_desc1->GetOriginShape().ToString());
    return FAILED;
  }

  return SUCCESS;
}

Status FixPipePass::FiltrNodeStrategyForEltWise(const FixPipeNodeInfo &node) const {
  if (node.GetNode()->GetInDataNodes().size() != TWOINPUTSIZE) {
    PrintNodeFilterReason(node, "input size is not 2");
    return FAILED;
  }
  auto input_desc0 = node.GetNode()->GetOpDesc()->MutableInputDesc(0);
  auto input_desc1 = node.GetNode()->GetOpDesc()->MutableInputDesc(1);
  if (input_desc0 == nullptr || input_desc1 == nullptr) {
    return FAILED;
  }
  if (input_desc0->GetFormat() != input_desc1->GetFormat()) {
    PrintNodeFilterReason(node, "input1 or input2 format is not same, ", "input0 is ",
                          static_cast<uint32_t>(input_desc0->GetFormat()), "input1 is ",
                          static_cast<uint32_t>(input_desc1->GetFormat()));
    return FAILED;
  }
  if (CheckEltWiseShapeIsSame(node, input_desc0, input_desc1) != SUCCESS) {
    return FAILED;
  }
  if ((input_desc0->GetDataType() != ge::DT_FLOAT16) || (input_desc1->GetDataType() != ge::DT_FLOAT16)) {
    PrintNodeFilterReason(node, "input1 or input2 data type is not fp16, ", "input0 is ",
                          GetStrByDataTypeVec({input_desc0->GetDataType()}), "input1 is ",
                          GetStrByDataTypeVec({input_desc1->GetDataType()}));
    return FAILED;
  }
  if (node.GetNode()->GetType() == ADD) {
    return SUCCESS;
  } else if (node.GetNode()->GetType() == ELTWISE) {
    auto node_type = GetEltWiseType(node);
    if (node_type == ADD || node_type == ELTWISE) {
      return SUCCESS;
    }
  }
  ge::NodePtr cur_pass_pre_node = nullptr;
  cur_pass_pre_node = node.GetNode()->GetOpDesc()->TryGetExtAttr(FIXPIPE_TMP_PRE_PASS_NODE,
                                                                 cur_pass_pre_node);
  if (cur_pass_pre_node == nullptr) {
    return SUCCESS;
  }
  if (HasInput1Node(node.GetNode()) != SUCCESS) {
    return FAILED;
  }
  auto input1_node = node.GetNode()->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  if (input1_node == cur_pass_pre_node) {
    PrintNodeFilterReason(node, "input1 node is same wiht cur pass pre node, ", "input0 is ", input1_node->GetName(),
                          "cur pass pre node is ", cur_pass_pre_node->GetName());
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipePass::JudgeIsMatch(const FixPipeNodeInfo &node, stack<uint32_t> &cur_index, uint32_t &ret_index) const {
  if (!IsInWhitelist(node)) {
    FE_LOGD("geIsMatch node isn't inwhitelist name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (!node.GetIsHeadNode() && IsCubeOpType(node.GetNode()) != 0) {
    FE_LOGD("JudgeIsMatch node iscube but node headnode name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (cur_index.size() > m_idxtonodetypes_.size()) {
    FE_LOGD("JudgeIsMatch cur_index size = %zu  m_idxtonodetypes_ size = %zu", cur_index.size(),
            m_idxtonodetypes_.size());
    return FAILED;
  }
  if (!cur_index.empty() && cur_index.top() >= static_cast<uint32_t>(m_idxtonodetypes_.size() - 1)) {
    FE_LOGD("JudgeIsMatch cur_index is last top = %u  m_idxtonodetypes_ size = %zu", cur_index.top(),
            m_idxtonodetypes_.size());
    return FAILED;
  }
  if (!JudgeCachePass(node, cur_index, ret_index)) {
    FE_LOGD("JudgeIsMatch node isnt JudgeCachePass name = %s type = %s", node.GetNode()->GetName().c_str(),
            node.GetNode()->GetType().c_str());
    return FAILED;
  }
  if (FiltrNodeStrategy(node) != SUCCESS) {
    return FAILED;
  }
  FE_LOGD("JudgeIsMatch node is true name = %s type = %s", node.GetNode()->GetName().c_str(),
          node.GetNode()->GetType().c_str());
  return SUCCESS;
}

void FixPipePass::GetFusionNodes(const stack<FixPipeNodeInfo> &cur_pass,
                                 std::vector<ge::NodePtr> &fusion_nodes) const {
  stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  while (!tmp_pass.empty()) {
    fusion_nodes.emplace_back(tmp_pass.top().GetNode());
    tmp_pass.pop();
  }
}

std::string FixPipePass::GetCubeType(const stack<FixPipeNodeInfo> &cur_pass) const {
  stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  ge::NodePtr node;
  while (!tmp_pass.empty()) {
    node = tmp_pass.top().GetNode();
    tmp_pass.pop();
  }
  return GetMergeInputNodeType(node);
}

std::string FixPipePass::GetMergeInputNodeType(const ge::NodePtr &merge_node) const {
  auto merge_nodetype = merge_node->GetType();
  if (merge_nodetype != MERGE) {
    if (merge_nodetype == TRANSDATA) {
      return merge_node->GetInDataNodes().at(0)->GetType();
    } else {
      return merge_nodetype;
    }
  } else {
    for (const auto &input_node : merge_node->GetInDataNodes()) {
      if (input_node != nullptr && input_node->GetType() == CONV2D) {
        return CONV2D;
      }
    }
    return merge_nodetype;
  }
}

ge::NodePtr GetCubeNode(const stack<FixPipeNodeInfo> &cur_pass) {
  stack<FixPipeNodeInfo> tmp_pass(cur_pass);
  ge::NodePtr node = nullptr;
  while (!tmp_pass.empty()) {
    node = tmp_pass.top().GetNode();
    tmp_pass.pop();
  }
  return node;
}

void GetPath(ge::NodePtr &input_node, ge::NodePtr &cube_node, int32_t &path_size) {
  int32_t max_depth = kEltMaxDepth;
  ge::NodePtr cur_node = input_node;
  while (max_depth > 0) {
    if (cur_node == nullptr) {
      break;
    }
    if (cur_node == cube_node) {
      path_size++;
      break;
    }
    auto cur_in_nodes = cur_node->GetInDataNodes();
    if (!cur_in_nodes.empty()) {
      cur_node = cur_in_nodes.at(0);
    } else {
      break;
    }
    max_depth--;
  }
}

void FixPipePass::GenerateMatchedPassesImpl(FixPipeNodeInfo &node,
                                            FixpipeMatchParams &fp_mch_params) {
  uint32_t tmp_cur_index = 0;
  const auto &fixpipe_node = node.GetNode();
  FE_LOGD("GenerateMatchedPassesImpl start node name = %s type = %s", fixpipe_node->GetName().c_str(),
          fixpipe_node->GetType().c_str());
  Status ret = JudgeIsMatch(node, fp_mch_params.cur_index, tmp_cur_index);
  if (ret != SUCCESS) {
    FE_LOGD("GenerateMatchedPassesImpl node can't be fixpipe name =%s type = %s", fixpipe_node->GetName().c_str(),
            fixpipe_node->GetType().c_str());
    node.SetNodeFixpipeability(NODECANTACCES);
    return;
  }
  if (fp_mch_params.cur_index.size() > 1) {
    ret = FiltrNodeStrategyForQuant(node, fp_mch_params.cur_pass.top());
    if (ret != SUCCESS) {
      FE_LOGD("GenerateMatchedPassesImpl post relu+quant node can't be fixpipe name = %s type = %s",
              fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str());
      node.SetNodeFixpipeability(NODECANTACCES);
      return;
    }
  }
  /* check eltwise node has cycle or not
   * case:    Conv2D--->relu--->eltwise
   *             |_____________/
   * if eltwise node fusion as fixpipe, there is a cycle
   * in case, only relu can fusion
   */
  if (m_idxtonodetypes_[tmp_cur_index].GetName() == POSTELTWISEUNIT) {
    ge::NodePtr cube_node = GetCubeNode(fp_mch_params.cur_pass);
    int32_t path_size = 0;
    for (auto &input_node : fixpipe_node->GetInDataNodes()) {
      GetPath(input_node, cube_node, path_size);
    }
    if (path_size > 1) {
      node.SetNodeFixpipeability(NODECANTACCES);
      ge::AttrUtils::SetBool(fixpipe_node->GetOpDesc(), kNotSupportFixpipeFusion, true);
      FE_LOGD("GenerateMatchedPassesImpl node(%s) attr(not_support_fixpipe_fusion) is true.",
              fixpipe_node->GetName().c_str());
      not_support_fixpipe_fusion_nodes_.emplace_back(fixpipe_node);
      return;
    }
  }
  std::vector<ge::NodePtr> fusion_nodes;
  GetFusionNodes(fp_mch_params.cur_pass, fusion_nodes);
  fusion_nodes.emplace_back(fixpipe_node);

  std::vector<std::vector<ge::NodePtr>> cycle_nodes;
  cycle_nodes.emplace_back(fusion_nodes);
  if (cycle_detector_->HasDetectedCycle(cycle_nodes)) {
    node.SetNodeFixpipeability(NODECANTACCES);
    return;
  }
  node.SetNodeFixpipeability(1);
  node.SetBelongUnitType(m_idxtonodetypes_[tmp_cur_index].GetName());
  node.SetBelongUnitIndex(tmp_cur_index);
  fp_mch_params.cur_pass.push(node);
  fp_mch_params.cur_index.push(tmp_cur_index);
  FE_LOGD("GenerateMatchedPassesImpl node can fixpipe name = %s type = %s belong_unitname = %s index = %d",
          fixpipe_node->GetName().c_str(), fixpipe_node->GetType().c_str(), node.GetBelongUnitType().c_str(),
          tmp_cur_index);

  GenerateMatchedPassesFromStack(fp_mch_params.cur_pass, fp_mch_params.fixpipe_index++, tmp_cur_index);
  ge::Node::Vistor<ge::NodePtr> out_nodes = fixpipe_node->GetOutDataNodes();
  std::string cube_type = GetCubeType(fp_mch_params.cur_pass);
  if (out_nodes.size() > 1) {
    if (!PlatformUtils::Instance().IsFixpipeSupportMultiOutput()) {
      FE_LOGD("GenerateMatchedPassesImpl node outnode fixpipe name = %s type = %s", fixpipe_node->GetName().c_str(),
              fixpipe_node->GetType().c_str());
      fp_mch_params.cur_index.pop();
      fp_mch_params.cur_pass.pop();
      return;
    }
    if (FIXPIPE_DOUBLE_OUTPUT_SUPPORT_SET.count(cube_type) == 0 &&
        !HasConv2dTransposeSupportMultiOutput(fixpipe_node)) {
      fp_mch_params.cur_index.pop();
      fp_mch_params.cur_pass.pop();
      return;
    }
  }
  for (auto &out_node : out_nodes) {
    FE_LOGD(" GenerateMatchedPassesImpl node outnode fixpipe name = %s type = %s", out_node->GetName().c_str(),
            out_node->GetType().c_str());
    (void)out_node->GetOpDesc()->SetExtAttr(FIXPIPE_TMP_PRE_PASS_NODE, fixpipe_node);
    FixPipeNodeInfo grandnode(out_node, node.GetCubeNode());
    GenerateMatchedPassesImpl(grandnode, fp_mch_params);
  }
  fp_mch_params.cur_index.pop();
  fp_mch_params.cur_pass.pop();
  return;
}

void FixPipePass::GenerateMatchedPassesFromStack(const stack<FixPipeNodeInfo> &cur_pass, const uint32_t &pass_index,
                                                 const uint32_t &cur_index) {
  stack<FixPipeNodeInfo> print_pass(cur_pass);
  FixPipePassInfo tmp_pass;
  tmp_pass.m_flag = 0;
  tmp_pass.pass_index = pass_index;
  tmp_pass.unit_index = cur_index;
  stack<FixPipeNodeInfo> res_pass;
  while (!print_pass.empty()) {
    auto node = print_pass.top();
    res_pass.push(node);
    print_pass.pop();
  }
  while (!res_pass.empty()) {
    auto node = res_pass.top();
    tmp_pass.m_opnodes.push_back(node);
    res_pass.pop();
  }
  ChangeOrInsertPass(tmp_pass);
  return;
}

Status FixPipePass::ModfiyMatchedPasses() {
  FE_LOGD("Start");
  if (m_matchpasses_.empty()) {
    return FAILED;
  }
  std::vector<FixPipePassInfo> tmp_passes(m_matchpasses_);
  m_matchpasses_.clear();
  for (auto &tmp_pass : tmp_passes) {
    if (!NeedToCutPass(tmp_pass)) {
      FE_LOGD("ModfiyMatchedPasses pass dont needtocut id = %d", tmp_pass.pass_index);
      m_matchpasses_.push_back(tmp_pass);
    }
  }
  ModfiyMatchedPasseSecRound();
  return SUCCESS;
}

uint32_t FixPipePass::GetUnitIndex(const FixPipePassInfo &fixpipe_pass, const FixPipeNodeInfo &fixpipe_node) {
  uint32_t unit_index = 0;
  if (!fixpipe_pass.m_opnodes.empty()) {
    for (uint32_t i = fixpipe_pass.unit_index + 1; i < static_cast<uint32_t>(m_idxtonodetypes_.size()); i++) {
      bool find_flag = GetNodeIndex(fixpipe_node, i);
      if (find_flag) {
        unit_index = i;
        break;
      }
    }
  }
  return unit_index;
}

Status FixPipePass::ModfiyMatchedPasseSecRound() {
  FE_LOGD("Start sec round");
  if (m_matchpasses_.empty()) {
    return SUCCESS;
  }
  ge::NodePtr cube_node = m_matchpasses_[0].m_opnodes[0].GetNode();
  std::string cube_type = GetMergeInputNodeType(cube_node);
  if (FIXPIPE_DOUBLE_OUTPUT_SUPPORT_SET.find(cube_type) == FIXPIPE_DOUBLE_OUTPUT_SUPPORT_SET.end() &&
      m_matchpasses_.size() <= kFixpipeNodeLimited) {
    return SUCCESS;
  } else if (m_matchpasses_.size() == 1) {
    return SUCCESS;
  }
  // each pass, max length is 7
  int32_t min_length = kMaxDepth;
  for (auto &pass : m_matchpasses_) {
    min_length = std::min(min_length, static_cast<int32_t>(pass.m_opnodes.size()));
  }
  std::unordered_set<ge::NodePtr> fixpipe_nodes;
  std::map<ge::NodePtr, FixPipeNodeInfo> fixpipe_info;
  for (auto &pass : m_matchpasses_) {
    auto pass_nodes = pass.m_opnodes;
    for (auto &pass_node : pass_nodes) {
      fixpipe_nodes.emplace(pass_node.GetNode());
      fixpipe_info[pass_node.GetNode()] = pass_node;
    }
  }

  ge::vector<ge::NodePtr> out_nodes;
  bool cube_not_fixpipe_out_flag = false;
  for (auto &node : cube_node->GetOutDataNodes()) {
    if (fixpipe_nodes.count(node) != 0) {
      out_nodes.emplace_back(node);
    } else {
      cube_not_fixpipe_out_flag = true;
    }
  }
  std::vector<std::vector<ge::NodePtr>> matched_pass;
  ge::NodePtr branch_node = nullptr;
  if (out_nodes.size() > 1) {
    branch_node = cube_node;
  } else {
    for (int32_t i = 1; i < min_length; i++) {
      if (m_matchpasses_[0].m_opnodes[i].GetNode()->GetOutDataNodes().size() > 1) {
        branch_node = m_matchpasses_[0].m_opnodes[i].GetNode();
        break;
      }
    }
  }
  if (branch_node == nullptr) {
    return SUCCESS;
  }
  if (cube_not_fixpipe_out_flag) {
    GenerateSinglePass(cube_node, matched_pass, fixpipe_nodes);
  } else {
    GeneratePass(cube_node, branch_node, matched_pass, fixpipe_nodes);
  }
  GenerateFixpipePasses(matched_pass, fixpipe_info);
  return SUCCESS;
}

void FixPipePass::GenerateSinglePass(ge::NodePtr &cube_node,
                                     std::vector<std::vector<ge::NodePtr>> &matched_pass,
                                     std::unordered_set<ge::NodePtr> &fixpipe_nodes) const {
  ge::NodePtr cur_node;
  std::vector<ge::NodePtr> pass;
  pass.emplace_back(cube_node);
  for (auto &node : cube_node->GetOutDataNodes()) {
    if (!matched_pass.empty()) {
      return;
    }
    if (fixpipe_nodes.count(node) > 0) {
      matched_pass.push_back(pass);
      cur_node = node;
      while (fixpipe_nodes.count(cur_node) > 0) {
        matched_pass.back().emplace_back(cur_node);
        if (cur_node->GetOutDataNodesSize() != 1) {
          break;
        }
        cur_node = cur_node->GetOutDataNodes().at(0);
      }
    }
  }
}

void FixPipePass::GeneratePass(ge::NodePtr &cube_node, ge::NodePtr &branch_node,
                               std::vector<std::vector<ge::NodePtr>> &matched_pass,
                               std::unordered_set<ge::NodePtr> &fixpipe_nodes) const {
  ge::NodePtr cur_node = cube_node;
  std::vector<ge::NodePtr> pass;
  while (cur_node != branch_node) {
    pass.emplace_back(cur_node);
    cur_node = cur_node->GetOutDataNodes().at(0);
  }
  pass.emplace_back(branch_node);
  size_t count = 0;
  if (branch_node->GetOutDataNodesSize() > static_cast<uint32_t>(kFixpipeNodeLimited)) {
    matched_pass.push_back(pass);
    count++;
  }
  for (auto &node : branch_node->GetOutDataNodes()) {
    if (count >= kFixpipeNodeLimited) {
      return;
    }
    if (fixpipe_nodes.count(node) > 0) {
      matched_pass.push_back(pass);
      count++;
      cur_node = node;
      while (fixpipe_nodes.count(cur_node) > 0) {
        matched_pass.back().emplace_back(cur_node);
        if (cur_node->GetOutDataNodesSize() != 1) {
          break;
        }
        cur_node = cur_node->GetOutDataNodes().at(0);
      }
    }
  }
  if (matched_pass.size() < kFixpipeNodeLimited) {
    matched_pass.push_back(pass);
  }
}

void FixPipePass::GenerateFixpipePasses(std::vector<std::vector<ge::NodePtr>> &matched_pass,
                                        std::map<ge::NodePtr, FixPipeNodeInfo> &fixpipe_info) {
  m_matchpasses_.clear();
  uint32_t index_count = 0;
  for (auto &pass : matched_pass) {
    if (pass.size() < kPassMinSize) {
      continue;
    }
    FixPipePassInfo fixpipe_pass;
    fixpipe_pass.m_flag = kPassFlag;
    fixpipe_pass.unit_index = 0;
    fixpipe_pass.pass_index = index_count;
    for (auto &node : pass) {
      auto fixpipe_node = fixpipe_info[node];
      uint32_t unit_index = GetUnitIndex(fixpipe_pass, fixpipe_node);
      fixpipe_pass.m_opnodes.emplace_back(fixpipe_node);
      fixpipe_pass.unit_index = unit_index;
    }
    index_count++;
    m_matchpasses_.emplace_back(fixpipe_pass);
  }
}

void FixPipePass::ChangeOrInsertPass(FixPipePassInfo &tmp_pass) {
  bool find_flag = false;
  for (auto &m_already_pass : m_matchpasses_) {
    if (m_already_pass.m_opnodes.size() != tmp_pass.m_opnodes.size()) {
      continue;
    }
    bool m_find_flag = true;
    for (uint32_t index = 0; index < static_cast<uint32_t>(m_already_pass.m_opnodes.size()); index++) {
      if (m_already_pass.m_opnodes[index].GetNode()->GetName() != tmp_pass.m_opnodes[index].GetNode()->GetName()) {
        m_find_flag = false;
        FE_LOGD("ChangeOrInsertPass false index= %d", index);
        break;
      }
    }
    if (m_find_flag) {
      FE_LOGD("ChangeOrInsertPass find_flag = true");
      find_flag = true;
      break;
    }
  }
  if (!find_flag) {
    m_matchpasses_.push_back(tmp_pass);
  }
}

Status FixPipePass::GenerateMatchedPasses(FixPipeNodeInfo &conv_node, std::vector<ge::NodePtr> &new_nodes) {
  if (!m_matchpasses_.empty()) {
    FE_LOGI("GenerateMatchedPasses WARNNIGN passes already exist.");
  }
  FixpipeMatchParams fp_mch_params(new_nodes);
  GenerateMatchedPassesImpl(conv_node, fp_mch_params);
  return SUCCESS;
}

Status FixPipePass::RelinkHeadEdges(FixPipeNodeInfo &head_node, FixPipeNodeInfo &fixpipeenhancenode) const {
  if (head_node.GetNode()->GetOutDataAnchor(0) == nullptr) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkHeadEdges] head_node[%s] outdataanchor empty.",
                    head_node.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (fixpipeenhancenode.GetNode()->GetInDataAnchor(0) == nullptr) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkHeadEdges] fixpipenode [%s] indataanchor empty.",
                    fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (ge::GraphUtils::AddEdge(head_node.GetNode()->GetOutDataAnchor(0),
                              fixpipeenhancenode.GetNode()->GetInDataAnchor(0)) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkHeadEdges] Fail to add edge between src node [%s] and dst node[%s].",
                    head_node.GetNode()->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (head_node.GetNode()->GetOpDesc()->MutableOutputDesc(0) != nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(
        0, head_node.GetNode()->GetOpDesc()->MutableOutputDesc(0)->Clone());
  }
  return SUCCESS;
}

Status FixPipePass::RelinkOutputEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) const {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  if (!CheckIsInVector(match_pass.m_opnodes)) {
    return FAILED;
  }
  FixPipeNodeInfo last_tofuzednode = match_pass.m_opnodes[match_pass.m_opnodes.size() - 1];
  auto out_nodes_dataanchor = last_tofuzednode.GetNode()->GetOutDataAnchor(0);
  size_t out_data_size_num = last_tofuzednode.GetNode()->GetOutDataNodesSize();
  FE_LOGD("RelinkOpEdges 4 size = %zu", out_data_size_num);
  if (out_nodes_dataanchor == nullptr) {
    return SUCCESS;
  }
  for (auto &outnodes_peeranchor : out_nodes_dataanchor->GetPeerInDataAnchors()) {
    if (outnodes_peeranchor == nullptr) {
      continue;
    }
    auto outchild_node = outnodes_peeranchor->GetOwnerNode();
    FixPipeNodeInfo grandnode(outchild_node);
    if (!PreMatchAcorrdingToPass(match_pass, grandnode) || (out_data_size_num > 1)) {
      outnodes_peeranchor->UnlinkAll();
      if (!AddEdges(fixpipeenhancenode.GetNode()->GetOutDataAnchor(0), outnodes_peeranchor,
                    fixpipeenhancenode.GetNode(), outchild_node)) {
        return FAILED;
      } else {
        FE_LOGD("src_node = %s dst_node = %s", fixpipeenhancenode.GetNode()->GetName().c_str(),
                outchild_node->GetName().c_str());
      }
      (void)RemoveAnchor(out_nodes_dataanchor, outnodes_peeranchor);
      (void)RemoveAnchor(last_tofuzednode.GetNode()->GetOutControlAnchor(), outchild_node->GetInControlAnchor());
    }
  }
  return SUCCESS;
}

Status FixPipePass::RelinkAntiEltWiseEdges(ge::NodePtr inputfather_node, const FixPipeNodeInfo &tofuzednode,
                                           FixPipeNodeInfo &fixpipeenhancenode) {
  FixPipeNodePair nodepair(inputfather_node, tofuzednode.GetNode());
  m_toantiquantnodes_.emplace(inputfather_node);
  if (inputfather_node->GetInDataAnchor(0) != nullptr &&
      inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor() != nullptr &&
      fixpipeenhancenode.GetNode()->GetInDataAnchor(1) != nullptr) {
    if (ge::GraphUtils::AddEdge(inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor(),
                                fixpipeenhancenode.GetNode()->GetInDataAnchor(1)) != ge::GRAPH_SUCCESS) {
      REPORT_FE_ERROR(
          "[GraphOpt][FixpipePss][RelinkAntiEltWiseEdges]  Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (inputfather_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetOpDesc()->MutableOutputDesc(0) !=
      nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(1, inputfather_node->GetInDataAnchor(0)
                                                                      ->GetPeerOutAnchor()
                                                                      ->GetOwnerNode()
                                                                      ->GetOpDesc()
                                                                      ->MutableOutputDesc(0)
                                                                      ->Clone());
  }
  return SUCCESS;
}

Status FixPipePass::RelinkOtherEltWiseEdges(ge::OutDataAnchorPtr peer_anchor, const FixPipeNodeInfo &tofuzednode,
                                            FixPipeNodeInfo &fixpipeenhancenode, ge::NodePtr inputfather_node) const {
  if (peer_anchor != nullptr && fixpipeenhancenode.GetNode()->GetInDataAnchor(1) != nullptr) {
    if (ge::GraphUtils::AddEdge(peer_anchor, fixpipeenhancenode.GetNode()->GetInDataAnchor(1)) != ge::GRAPH_SUCCESS) {
      REPORT_FE_ERROR(
          "[GraphOpt][FixpipePss][RelinkOtherEltWiseEdges] Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (fixpipeenhancenode.GetNode()->GetInControlAnchor() != nullptr &&
      HasEdge(inputfather_node->GetOutControlAnchor(), tofuzednode.GetNode()->GetInControlAnchor())) {
    if (ge::GraphUtils::AddEdge(inputfather_node->GetOutControlAnchor(),
                                fixpipeenhancenode.GetNode()->GetInControlAnchor()) != ge::GRAPH_SUCCESS) {
      REPORT_FE_ERROR(
          "[GraphOpt][FixpipePss][RelinkOtherEltWiseEdges] Fail to add  edge between src node [%s] and dst node[%s].",
          inputfather_node->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
      return FAILED;
    }
  }
  if (inputfather_node->GetOpDesc()->MutableOutputDesc(0) != nullptr) {
    fixpipeenhancenode.GetNode()->GetOpDesc()->UpdateInputDesc(
        1, inputfather_node->GetOpDesc()->MutableOutputDesc(0)->Clone());
  }
  return SUCCESS;
}

Status FixPipePass::RelinkEltWiseEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  FE_LOGD("RelinkOpEdges 3");
  for (auto &tofuzednode : fixednodeids) {
    if (tofuzednode.GetBelongUnitType() == POSTELTWISEUNIT) {
      return RelinkEltWiseEdgesImpl(match_pass, tofuzednode, fixpipeenhancenode);
    }
  }
  return SUCCESS;
}

Status FixPipePass::RelinkEltWiseEdgesImpl(const FixPipePassInfo &match_pass, FixPipeNodeInfo &tofuzednode,
                                           FixPipeNodeInfo &fixpipeenhancenode) {
  FE_LOGD("RelinkOpEdges 3.1");
  for (auto &in_nodes_dataanchor : tofuzednode.GetNode()->GetAllInDataAnchors()) {
    if (in_nodes_dataanchor == nullptr) {
      FE_LOGD("in_nodes_dataanchor == null");
      continue;
    }
    auto peer_anchor = in_nodes_dataanchor->GetPeerOutAnchor();
    if (peer_anchor == nullptr) {
      FE_LOGD("peer_outanchor == null");
      continue;
    }
    auto inputfather_node = peer_anchor->GetOwnerNode();
    if (IsNodeInPass(match_pass.m_opnodes, inputfather_node)) {
      FE_LOGD("inputfathernode is infixpipenode name = %s", inputfather_node->GetName().c_str());
      continue;
    }
    if (inputfather_node->GetType() == ASCENDANTIQUANT) {
      return RelinkAntiEltWiseEdges(inputfather_node, tofuzednode, fixpipeenhancenode);
    } else {
      return RelinkOtherEltWiseEdges(peer_anchor, tofuzednode, fixpipeenhancenode, inputfather_node);
    }
  }
  return SUCCESS;
}

Status FixPipePass::RelinkOpEdges(FixPipeNodeInfo &head_node,
                                  const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) {
  if (RelinkHeadEdges(head_node, fixpipeenhancenode) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between head node [%s] and dst node[%s].",
                    head_node.GetNode()->GetName().c_str(), fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (RelinkEltWiseEdges(match_pass, fixpipeenhancenode) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between  dst node[%s].",
                    fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  if (RelinkOutputEdges(match_pass, fixpipeenhancenode) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][FixpipePss][RelinkOpEdges]  Fail to add edge between  dst node[%s].",
                    fixpipeenhancenode.GetNode()->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

bool FixPipePass::IsNodeInPass(const std::vector<FixPipeNodeInfo> &fixednodeids, const ge::NodePtr input_node) const {
  bool found = (fixednodeids.end() != std::find(fixednodeids.begin(), fixednodeids.end(), input_node));
  FE_LOGD("IsNodeInPass is %u name = %s type = %s", found, input_node->GetName().c_str(),
          input_node->GetType().c_str());
  return found;
}

Status FixPipePass::AddInputs(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                              ge::NodePtr fixpipenode, std::vector<ge::NodePtr> &new_nodes) {
  for (uint32_t i = FIXPIPE_INPUT_2_INDEX; i < 10; i++) {
    FixPipeFunctionParamPtr funtcparam;
    FE_MAKE_SHARED(funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, i), return FAILED);
    FixPipeAddInputPtr addinputptr = AddInputStrategy(match_pass, funtcparam);
    if (addinputptr != nullptr) {
      if (addinputptr->DoAddInput(graph, match_pass, funtcparam, new_nodes) != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status FixPipePass::AddInputDesc(ge::OpDescPtr cur_new_fixpipeopdesc) const {
  ge::GeShape shape{};
  ge::GeTensorDesc fakedesc(shape, ge::FORMAT_RESERVED, ge::DT_UNDEFINED);
  cur_new_fixpipeopdesc->AddInputDesc(X1INPUTNAME, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(X2INPUTNAME, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(QUANTSCALE0INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(RELUWEIGHT0INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(CLIPVALUE0INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(QUANTSCALE1INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(RELUWEIGHT1INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(CLIPVALUE1INPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(ANTIQUANTSACALEINPUT, fakedesc);
  cur_new_fixpipeopdesc->AddInputDesc(ANTIQUANTOFFSETINPUT, fakedesc);
  return SUCCESS;
}

ge::NodePtr FixPipePass::CreateFixpipeNode(const FixPipePassInfo &match_pass, const FixPipeNodeInfo &head_node,
                                           ge::ComputeGraph &graph) const {
  FE_LOGD("CreateFixpipeNode 1 ");
  bool need_judge = true;
  std::string op_name = head_node.GetNode()->GetOpDesc()->GetName() + "_pass." + std::to_string(match_pass.pass_index);
  ge::OpDescPtr fixpipenodedesc = nullptr;
  FE_MAKE_SHARED(fixpipenodedesc = std::make_shared<ge::OpDesc>(op_name, FIXPIPE), return nullptr);
  FE_CHECK(fixpipenodedesc == nullptr,
           REPORT_FE_ERROR("[GraphOpt][Fixpipepas][CrtHostNd] Fail to make shared of host op desc."),
           return nullptr);
  FE_LOGD("CreateFixpipeNode 2 ");
  ge::OpDescUtilsEx::SetType(fixpipenodedesc, FIXPIPE);
  (void)ge::AttrUtils::SetBool(fixpipenodedesc, ATTR_NEEDJUDGE_DTYPE, need_judge);
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  std::vector<std::string> fuzedoptypes;
  std::vector<std::string> activatefixpipeunits;
  std::string eltwiseops;
  for (auto &tofuzednode : fixednodeids) {
    fuzedoptypes.push_back(tofuzednode.GetNode()->GetType());
    activatefixpipeunits.push_back(tofuzednode.GetBelongUnitType());
    if (tofuzednode.GetBelongUnitType() == POSTELTWISEUNIT) {
      if (tofuzednode.GetNode()->GetType() == ELTWISE) {
        eltwiseops = GetEltWiseType(tofuzednode);
      } else {
        eltwiseops = tofuzednode.GetNode()->GetType();
      }
    }
  }
  if (fixednodeids[0].GetNode()->GetType() == ASCEND_DEQUANT &&
      ge::AttrUtils::HasAttr(fixednodeids[0].GetNode()->GetOpDesc(), ATTR_OFFSET)) {
    if (fixednodeids.size() > 1 && fixednodeids[1].GetBelongUnitType() == PREACTUNIT) {
      fuzedoptypes.insert(fuzedoptypes.cbegin() + INSERTWOINDEX, ASCEND_QUANT);
    } else {
      fuzedoptypes.insert(fuzedoptypes.cbegin() + 1, ASCEND_QUANT);
    }
  }
  StringUtils::ToUpperString(eltwiseops);
  (void)ge::AttrUtils::SetStr(fixpipenodedesc, ELTWISE_MODE, eltwiseops.substr(0, ELTWISEOPSUBSTRINDEX));
  (void)ge::AttrUtils::SetListStr(fixpipenodedesc, FUSIONOPLIST, fuzedoptypes);
  (void)ge::AttrUtils::SetListStr(fixpipenodedesc, ACTIVATIEUNIT, activatefixpipeunits);
  AddInputDesc(fixpipenodedesc);
  if (!CheckIsInVector(match_pass.m_opnodes)) {
    return nullptr;
  }
  FixPipeNodeInfo last_tofuzednode = match_pass.m_opnodes[match_pass.m_opnodes.size() - 1];
  fixpipenodedesc->AddOutputDesc("output", *(last_tofuzednode.GetNode()->GetOpDesc()->MutableOutputDesc(0)));
  FE_LOGD("CreateFixpipeNode node_name = %s.", op_name.c_str());

  ge::NodePtr fixpipenode = graph.AppendNodeKeepTopo(head_node.GetNode(), fixpipenodedesc);
  return fixpipenode;
}

Status FixPipePass::DeleteToFusedNodeEdge(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                          std::set<ge::NodePtr> &todeletenode) const {
  std::vector<FixPipeNodeInfo> fixednodeids(match_pass.m_opnodes.begin() + 1, match_pass.m_opnodes.end());
  for (auto &tofuzednode : fixednodeids) {
    if (graph.FindNode(tofuzednode.GetNode()->GetName()) == nullptr) {
      continue;
    }
    FE_LOGD("DeleteToFusedNodeEdge 2 name = %s type = %s", tofuzednode.GetNode()->GetName().c_str(),
            tofuzednode.GetNode()->GetType().c_str());
    todeletenode.emplace(tofuzednode.GetNode());
  }
  return SUCCESS;
}

Status FixPipePass::DeleteNode(const std::set<ge::NodePtr> &todeletenode) {
  for (auto &node : todeletenode) {
    (void)ge::GraphUtils::IsolateNode(node, {});
    (void)ge::GraphUtils::RemoveNodeWithoutRelink(node->GetOwnerComputeGraph(), node);
  }
  for (auto &node : m_toantiquantnodes_) {
    if (node == nullptr) {
      continue;
    } else {
      (void)ge::GraphUtils::IsolateNode(node, {});
      (void)ge::GraphUtils::RemoveNodeWithoutRelink(node->GetOwnerComputeGraph(), node);
    }
  }
  return SUCCESS;
}

void FixPipePass::UpdateCycleDetection(const ge::NodePtr &fixpipe_node,
                                       const std::vector<ge::NodePtr> &original_nodes) {
  if (original_nodes.empty()) {
    FE_LOGD("No need to update connection_matrix, no fusion nodes.");
    return;
  }
  FE_TIMECOST_START(ExpandAndUpdate);
  cycle_detector_->ExpandAndUpdate(original_nodes, fixpipe_node->GetName());
  FE_TIMECOST_END_LOGI(ExpandAndUpdate, "FixpipePass.UpdateCycleDetection");
  return;
}

Status FixPipePass::FusionImpl(FixPipeNodeInfo &head_node, ge::ComputeGraph &graph,
                               std::vector<ge::NodePtr> &new_nodes) {
  std::vector<ge::NodePtr> fixpipe_nodes;
  for (auto &pass : m_matchpasses_) {
    GraphPassUtil::OriginOpAttrsVec node_vec;
    std::vector<ge::NodePtr> original_nodes;
    std::unordered_set<ge::NodePtr> original_nodes_set;
    std::vector<ge::NodePtr> fusion_node_vec;
    for (auto &node : pass.m_opnodes) {
      /* 1. trans node is not original node
       * 2. cube node is not in the fusion node list, so we skip */
      const auto &node_ptr = node.GetNode();
      const std::string &op_type = node_ptr->GetType();
      bool is_cube_op = std::find(CUBE_OP_TYPE_VEC.begin(), CUBE_OP_TYPE_VEC.end(), op_type) != CUBE_OP_TYPE_VEC.end();
      if (!is_cube_op) {
        fusion_node_vec.emplace_back(node_ptr);
      }
      if (op_type == CAST || op_type == TRANSDATA || is_cube_op) {
        continue;
      }
      original_nodes_set.emplace(node_ptr);
      node_vec.emplace_back();
      node_vec.back().emplace_back(node_ptr->GetName());
      node_vec.back().emplace_back(op_type);
    }
    FE_LOGD("FusionImpl 1.1");
    ge::NodePtr fixpipenode = CreateFixpipeNode(pass, head_node, graph);
    FE_CHECK_NOTNULL(fixpipenode);
    FE_LOGD("FusionImpl 1.2");
    FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
    FE_LOGD("FusionImpl 1.3");
    AddInputs(graph, pass, fixpipenode, new_nodes);
    FE_LOGD("FusionImpl 1.4");
    RelinkOpEdges(head_node, pass, fixpipeenhancenode);
    FE_LOGD("FusionImpl 1.5");
    std::vector<ge::NodePtr> fusion_nodes;
    fusion_nodes.push_back(fixpipenode);
    original_nodes.assign(original_nodes_set.begin(), original_nodes_set.end());
    FE_CHECK_NOTNULL(cycle_detector_);
    UpdateCycleDetection(fixpipenode, fusion_node_vec);
    FE_LOGD("FusionImpl 1.6");
    (void)SetDataDumpAttr(original_nodes, fusion_nodes);
    GraphPassUtil::RecordOriginalOpAttrs(original_nodes, fixpipenode->GetOpDesc(), FIXPIPE_PASS_NAME, node_vec);
    GraphPassUtil::StoreAndUpdataOriginFusionPassName(fixpipenode->GetOpDesc(), original_nodes, FIXPIPE_PASS_NAME);
    fixpipe_nodes.push_back(fixpipenode);
  }
  FE_LOGD("Fixpipe_nodes size is %zu.", fixpipe_nodes.size());
  std::set<ge::NodePtr> todeletenode;
  for (auto &pass : m_matchpasses_) {
    DeleteToFusedNodeEdge(graph, pass, todeletenode);
  }
  DeleteNode(todeletenode);
  if (fixpipe_nodes.empty()) {
    return NOT_CHANGED;
  }
  for (const auto &node : fixpipe_nodes) {
    SetFixpipeRealtiveNodeScopeId(node);
  }
  return SUCCESS;
}

Status FixPipePass::InitInput2() {
  if (PlatformUtils::Instance().GetIsaArchVersion() != ISAArchVersion::EN_ISA_ARCH_V350) {
    FixPipeAddInputPtr strategy21ptr = nullptr;
    FE_MAKE_SHARED(strategy21ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy21>()),
                   return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDQUANT, strategy21ptr));
    FE_LOGD("strategy21 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDQUANT).c_str());
    FixPipeAddInputPtr strategy22ptr = nullptr;
    FE_MAKE_SHARED(strategy22ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy22>()),
                   return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDREQUANT, strategy22ptr));
    FE_LOGD("strategy22 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDREQUANT).c_str());
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT, strategy22ptr));
    FE_LOGD("strategy22 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT).c_str());
  } else {
    FixPipeAddInputPtr strategy23ptr = nullptr;
    FE_MAKE_SHARED(strategy23ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy23>()),
                   return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT, strategy23ptr));
    FE_LOGD("Add strategy23 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT).c_str());
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + RELU, strategy23ptr));
    FE_LOGD("Add strategy23 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + RELU).c_str());
    FixPipeAddInputPtr strategy24ptr = nullptr;
    FE_MAKE_SHARED(strategy24ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy24>()),
                   return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + LEAKYRELU, strategy24ptr));
    FE_LOGD("Add strategy24 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + LEAKYRELU).c_str());

    FixPipeAddInputPtr strategy25ptr = nullptr;
    FE_MAKE_SHARED(strategy25ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy25>()),
                 return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + PRELU, strategy25ptr));
    FE_LOGD("Add strategy25 name = %s", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + PRELU).c_str());

    FixPipeAddInputPtr pattern_dequant_lut_ptr = nullptr;
    FE_MAKE_SHARED(pattern_dequant_lut_ptr =
                       shared_ptr<FixPipeAddInputBase>(std::make_shared<AddInputStrategyDequntLut>()),
                   return FAILED);
    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + TANH, pattern_dequant_lut_ptr));
    FE_LOGD("Add strategy for pattern [%s]", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + TANH).c_str());

    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + ELU, pattern_dequant_lut_ptr));
    FE_LOGD("Add strategy for pattern [%s]", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + ELU).c_str());

    m_opmaps_.emplace(make_pair(QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + SIGMOID, pattern_dequant_lut_ptr));
    FE_LOGD("Add strategy for pattern [%s]", (QUANTSCALE0INPUT + ":" + ASCENDDEQUANT + "_" + SIGMOID).c_str());
  }
  return SUCCESS;
}

Status FixPipePass::InitInput3() {
  if (PlatformUtils::Instance().GetIsaArchVersion() == ISAArchVersion::EN_ISA_ARCH_V350) {
    FE_LOGD("There is no need to init strategy for input3 while soc version is [%s].",
            PlatformUtils::Instance().GetSocVersion().c_str());
    return SUCCESS;
  }
  FixPipeAddInputPtr strategy31ptr = nullptr;
  FE_MAKE_SHARED(strategy31ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy31>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDQUANT + "_" + PRELU, strategy31ptr));
  FE_LOGD("strategy31 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDQUANT + "_" + PRELU).c_str());
  FixPipeAddInputPtr strategy32ptr = nullptr;
  FE_MAKE_SHARED(strategy32ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy32>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDDEQUANT + "_" + PRELU, strategy32ptr));
  FE_LOGD("strategy32 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDDEQUANT + "_" + PRELU).c_str());
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDREQUANT + "_" + PRELU, strategy32ptr));
  FE_LOGD("strategy32 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDREQUANT + "_" + PRELU).c_str());
  FixPipeAddInputPtr strategy33ptr = nullptr;
  FE_MAKE_SHARED(strategy33ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy33>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + PRELU, strategy33ptr));
  FE_LOGD("strategy33 name = %s", (RELUWEIGHT0INPUT + ":" + PRELU).c_str());
  FixPipeAddInputPtr strategy34ptr = nullptr;
  FE_MAKE_SHARED(strategy34ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy34>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDQUANT + "_" + LEAKYRELU, strategy34ptr));
  FE_LOGD("strategy34 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDQUANT + "_" + LEAKYRELU).c_str());
  FixPipeAddInputPtr strategy35ptr = nullptr;
  FE_MAKE_SHARED(strategy35ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy35>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDDEQUANT + "_" + LEAKYRELU, strategy35ptr));
  FE_LOGD("strategy35 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDDEQUANT + "_" + LEAKYRELU).c_str());
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + ASCENDREQUANT + "_" + LEAKYRELU, strategy35ptr));
  FE_LOGD("strategy35 name = %s", (RELUWEIGHT0INPUT + ":" + ASCENDREQUANT + "_" + LEAKYRELU).c_str());
  FixPipeAddInputPtr strategy36ptr = nullptr;
  FE_MAKE_SHARED(strategy36ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy36>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + LEAKYRELU, strategy36ptr));
  FE_LOGD("strategy36 name = %s", (RELUWEIGHT0INPUT + ":" + LEAKYRELU).c_str());
  FixPipeAddInputPtr strategy37ptr = nullptr;
  FE_MAKE_SHARED(strategy37ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy37>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + CAST + "_" + PRELU, strategy37ptr));
  FE_LOGD("strategy37 name = %s", (RELUWEIGHT0INPUT + ":" + CAST + "_" + PRELU).c_str());
  FixPipeAddInputPtr strategy38ptr = nullptr;
  FE_MAKE_SHARED(strategy38ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy38>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT0INPUT + ":" + CAST + "_" + LEAKYRELU, strategy38ptr));
  FE_LOGD("strategy38 name = %s", (RELUWEIGHT0INPUT + ":" + CAST + "_" + LEAKYRELU).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInput4() {
  FixPipeAddInputPtr strategy41ptr = nullptr;
  FE_MAKE_SHARED(strategy41ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy41>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(CLIPVALUE0INPUT + ":" + RELU6, strategy41ptr));
  FE_LOGD("strategy41 name = %s", (CLIPVALUE0INPUT + ":" + RELU6).c_str());
  FixPipeAddInputPtr strategy42ptr = nullptr;
  FE_MAKE_SHARED(strategy42ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy42>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(CLIPVALUE0INPUT + ":" + ASCENDQUANT + "_" + RELU6, strategy42ptr));
  FE_LOGD("strategy42 name = %s", (CLIPVALUE0INPUT + ":" + ASCENDQUANT + "_" + RELU6).c_str());
  FixPipeAddInputPtr strategy43ptr = nullptr;
  FE_MAKE_SHARED(strategy43ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy43>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(CLIPVALUE0INPUT + ":" + ASCENDDEQUANT + "_" + RELU6, strategy43ptr));
  FE_LOGD("strategy43 name = %s", (CLIPVALUE0INPUT + ":" + ASCENDDEQUANT + "_" + RELU6).c_str());
  m_opmaps_.emplace(make_pair(CLIPVALUE0INPUT + ":" + ASCENDREQUANT + "_" + RELU6, strategy43ptr));
  FE_LOGD("strategy43 name = %s", (CLIPVALUE0INPUT + ":" + ASCENDREQUANT + "_" + RELU6).c_str());
  FixPipeAddInputPtr strategy44ptr = nullptr;
  FE_MAKE_SHARED(strategy44ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy44>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(CLIPVALUE0INPUT + ":" + CAST + "_" + RELU6, strategy44ptr));
  FE_LOGD("strategy44 name = %s", (CLIPVALUE0INPUT + ":" + CAST + "_" + RELU6).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInput5() {
  FixPipeAddInputPtr strategy5xptr = nullptr;
  if (PlatformUtils::Instance().GetIsaArchVersion() != ISAArchVersion::EN_ISA_ARCH_V350) {
    FE_MAKE_SHARED(strategy5xptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy51>()),
                   return FAILED);
  } else {
    FE_MAKE_SHARED(strategy5xptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy52>()),
                   return FAILED);
  }
  m_opmaps_.emplace(make_pair(QUANTSCALE1INPUT + ":" + ASCENDQUANT, strategy5xptr));
  FE_LOGD("strategy5x name = %s", (QUANTSCALE1INPUT + ":" + ASCENDQUANT).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInput6() {
  FixPipeAddInputPtr strategy61ptr = nullptr;
  FE_MAKE_SHARED(strategy61ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy61>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT1INPUT + ":" + PRELU + "_" + ASCENDQUANT, strategy61ptr));
  FE_LOGD("strategy61 name = %s", (RELUWEIGHT1INPUT + ":" + PRELU + "_" + ASCENDQUANT).c_str());

  FixPipeAddInputPtr strategy62ptr = nullptr;
  FE_MAKE_SHARED(strategy62ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy62>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT1INPUT + ":" + PRELU, strategy62ptr));
  FE_LOGD("strategy62 name = %s", (RELUWEIGHT1INPUT + ":" + PRELU).c_str());

  FixPipeAddInputPtr strategy63ptr = nullptr;
  FE_MAKE_SHARED(strategy63ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy63>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT1INPUT + ":" + LEAKYRELU + "_" + ASCENDQUANT, strategy63ptr));
  FE_LOGD("strategy63 name = %s", (RELUWEIGHT1INPUT + ":" + LEAKYRELU + "_" + ASCENDQUANT).c_str());
  FixPipeAddInputPtr strategy64ptr = nullptr;
  FE_MAKE_SHARED(strategy64ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy64>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(RELUWEIGHT1INPUT + ":" + LEAKYRELU, strategy64ptr));
  FE_LOGD("strategy64 name = %s", (RELUWEIGHT1INPUT + ":" + LEAKYRELU).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInput7() {
  FixPipeAddInputPtr strategy71ptr = nullptr;
  FE_MAKE_SHARED(strategy71ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy71>()),
                 return FAILED);
  FixPipeAddInputPtr strategy72ptr = nullptr;
  FE_MAKE_SHARED(strategy72ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy72>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(CLIPVALUE1INPUT + ":" + RELU6, strategy71ptr));
  FE_LOGD("strategy71 name = %s", (CLIPVALUE1INPUT + ":" + RELU6).c_str());
  m_opmaps_.emplace(make_pair(CLIPVALUE1INPUT + ":" + RELU6 + "_" + ASCENDQUANT, strategy72ptr));
  FE_LOGD("strategy72 name = %s", (CLIPVALUE1INPUT + ":" + RELU6 + "_" + ASCENDQUANT).c_str());
  return SUCCESS;
}


Status FixPipePass::InitInput8() {
  FixPipeAddInputPtr strategy81ptr = nullptr;
  FE_MAKE_SHARED(strategy81ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy81>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(ANTIQUANTSACALEINPUT + ":" + ASCENDANTIQUANT, strategy81ptr));
  FE_LOGD("strategy81 name = %s", (ANTIQUANTSACALEINPUT + ":" + ASCENDANTIQUANT).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInput9() {
  FixPipeAddInputPtr strategy91ptr = nullptr;
  FE_MAKE_SHARED(strategy91ptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategy91>()),
                 return FAILED);
  m_opmaps_.emplace(make_pair(ANTIQUANTOFFSETINPUT + ":" + ASCENDANTIQUANT, strategy91ptr));
  FE_LOGD("strategy91 name = %s", (ANTIQUANTOFFSETINPUT + ":" + ASCENDANTIQUANT).c_str());
  return SUCCESS;
}

Status FixPipePass::InitInputDefault() {
  FixPipeAddInputPtr strategydefaultptr = nullptr;
  FE_MAKE_SHARED(
      strategydefaultptr = shared_ptr<FixPipeAddInputBase>(std::make_shared<FixPipeAddInputStrategyDefault>()),
      return FAILED);
  m_opmaps_.emplace(make_pair("DEFAULT", strategydefaultptr));
  FE_LOGD("strategydefault name = DEFAULT");
  return SUCCESS;
}

Status FixPipePass::Init() {
  if (InitInput2() != SUCCESS) {
    return FAILED;
  }
  if (InitInput3() != SUCCESS) {
    return FAILED;
  }
  if (InitInput4() != SUCCESS) {
    return FAILED;
  }
  if (InitInput5() != SUCCESS) {
    return FAILED;
  }
  if (InitInput6() != SUCCESS) {
    return FAILED;
  }
  if (InitInput7() != SUCCESS) {
    return FAILED;
  }
  if (InitInput8() != SUCCESS) {
    return FAILED;
  }
  if (InitInput9() != SUCCESS) {
    return FAILED;
  }
  if (InitInputDefault() != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

void FixPipePass::ClearPasses() {
  m_matchpasses_.clear();
  m_toantiquantnodes_.clear();
  m_idxtonodetypes_.clear();
  unitmapindex_.clear();
  not_support_fixpipe_fusion_nodes_.clear();
}

bool FixPipePass::CheckMatmulNotSupport(const ge::NodePtr &conv_node) const {
  if (MATMUL_LIST.count(conv_node->GetType()) == 0) {
    return false;
  }
  auto input_desc0 = conv_node->GetOpDesc()->MutableInputDesc(0);
  auto input_desc1 = conv_node->GetOpDesc()->MutableInputDesc(1);
  auto output_desc = conv_node->GetOpDesc()->MutableOutputDesc(0);
  if (input_desc0 == nullptr || input_desc1 == nullptr || output_desc == nullptr) {
    return false;
  }

  const ge::GeShape &out_shape = output_desc->GetShape();
  // matmul fp32&c0=16 not support fixpipe fusion
  bool not_support_fixpipe = output_desc->GetDataType() == ge::DT_FLOAT &&
                             ge::GetPrimaryFormat(output_desc->GetFormat()) == ge::FORMAT_FRACTAL_NZ &&
                             out_shape.GetDimNum() > 0 &&
                             out_shape.GetDims().back() == SHAPE_NUMBER_16;
  if (not_support_fixpipe) {
    return true;
  }
  // matmul int32 in int32 out not support fixpipe fusion
  not_support_fixpipe = input_desc0->GetDataType() == ge::DT_INT32 &&
                        input_desc1->GetDataType() == ge::DT_INT32 &&
                        output_desc->GetDataType() == ge::DT_INT32;
  bool skip_fixpipe = (ge::GetPrimaryFormat(input_desc0->GetFormat()) == ge::FORMAT_ND) ||
      (ge::GetPrimaryFormat(input_desc1->GetFormat()) ==  ge::FORMAT_ND);
  if (not_support_fixpipe || skip_fixpipe) {
    return true;
  }
  // matmul itself used fixpipe,dont need to do fixpipe if output has one of 'NHWC','NCHW','HWCN','NCDHW','ND'
  if (MATMUL_OUTPUT_NOT_SUPPORT_SET.count(output_desc->GetFormat()) != 0) {
    return true;
  }
  return false;
}

bool FixPipePass::CheckConv3DNotSupport(const ge::NodePtr &conv_node) const {
  if (conv_node->GetType() != CONV3D) {
    return false;
  }
  auto input_desc = conv_node->GetOpDesc()->MutableInputDesc(0);
  if (input_desc == nullptr) {
    return false;
  }

  if (input_desc->GetDataType() == ge::DT_FLOAT) {
    return true;
  }
  return false;
}

void FixPipePass::CollectSwitchMergeNodes(const ge::NodePtr &cube_node,
                                          std::vector<ge::NodePtr> &fixpipe_nodes) const {
  fixpipe_nodes.emplace_back(cube_node);
  if (cube_node->GetType() != MERGE) {
    return;
  }
  const auto input_nodes = cube_node->GetInDataNodes();
  if (input_nodes.empty()) {
    return;
  }
  std::vector<ge::NodePtr> switch_nodes;
  for (const auto &in_anchor : input_nodes.at(0)->GetAllInDataAnchors()) {
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr || peer_out_anchor->GetOwnerNode() == nullptr) {
      continue;
    }
    const auto peer_node = peer_out_anchor->GetOwnerNode();
    if (peer_node->GetType() == SWITCH) {
      switch_nodes.emplace_back(peer_node);
    }
  }

  if (!switch_nodes.empty()) {
    for (const auto &node : input_nodes) {
      fixpipe_nodes.emplace_back(node);
    }
    for (const auto &node : switch_nodes) {
      fixpipe_nodes.emplace_back(node);
    }
  }
  return;
}

void FixPipePass::CollectFixpipe(const ge::NodePtr &cube_node, std::vector<ge::NodePtr> &fixpipe_nodes) const {
  if (cube_node == nullptr) {
    return;
  }
  for (const auto &out_anchor : cube_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      continue;
    }
    auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
    for (const auto &peer_in_anchor : peer_in_anchors) {
      if (peer_in_anchor == nullptr) {
        continue;
      }
      auto peer_node = peer_in_anchor->GetOwnerNode();
      if (peer_node == nullptr) {
        continue;
      }
      if (peer_node->GetType() == FIXPIPE) {
        if (peer_in_anchor->GetIdx() == 0) {
          fixpipe_nodes.emplace_back(peer_node);
        }
      } else {
        continue;
      }
    }
  }
}

void FixPipePass::CommonCollectFixpipeRelativeNodes(const ge::NodePtr &node,
                                                    std::vector<ge::NodePtr> &fixpipe_nodes) const {
  auto in_data_nodes = node->GetInDataNodes();
  if (in_data_nodes.size() == 0) {
    return;
  }
  ge::NodePtr cube_node = in_data_nodes.at(0);
  if (cube_node == nullptr) {
    return;
  }
  CollectSwitchMergeNodes(cube_node, fixpipe_nodes);
  CollectFixpipe(cube_node, fixpipe_nodes);
}

void FixPipePass::SetFixpipeRealtiveNodeScopeId(const ge::NodePtr &node) const {
  if (node->GetType() != FIXPIPE) {
    return;
  }
  int64_t fixpipe_scope_id = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kSameFixpipeNodeScope, fixpipe_scope_id);
  if (fixpipe_scope_id != 0) {
    return;
  }
  std::vector<ge::NodePtr> fixpipe_nodes;
  CommonCollectFixpipeRelativeNodes(node, fixpipe_nodes);
  if (fixpipe_nodes.empty()) {
    return;
  }
  fixpipe_scope_id = ScopeAllocator::Instance().AllocateFixpipeScopeId();
  for (auto setnode : fixpipe_nodes) {
    if (setnode == nullptr || setnode->GetOpDesc() == nullptr) {
      continue;
    }
    (void)ge::AttrUtils::SetInt(setnode->GetOpDesc(), kSameFixpipeNodeScope, fixpipe_scope_id);
  }
}

Status FixPipePass::CheckSupport(ge::NodePtr &conv_node) const {
  FE_CHECK(conv_node == nullptr, REPORT_FE_ERROR("[GraphOpt][FixpipePss][Fusion] Conv node is nullptr."),
           return FAILED);
  if (UnknownShapeUtils::IsUnknownShapeOp(*conv_node->GetOpDesc())) {
    return NOT_CHANGED;
  }
  if (CheckMatmulNotSupport(conv_node)) {
    return NOT_CHANGED;
  }
  if (CheckConv3DNotSupport(conv_node)) {
    return NOT_CHANGED;
  }
  return SUCCESS;
}

Status FixPipePass::Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) {
  ClearPasses();
  if (!ReadConfig(PlatformUtils::Instance().GetIsaArchVersion() == ISAArchVersion::EN_ISA_ARCH_V350)) {
    return NOT_CHANGED;
  }
  if (Init() != SUCCESS) {
    FE_LOGD("Fusion init failed.");
    return NOT_CHANGED;
  }
  ge::NodePtr conv_node = GetNodeFromMapping(PATTERN_CONV, mapping);
  if (CheckSupport(conv_node) != SUCCESS) {
    return NOT_CHANGED;
  }
  SetFixpipeAbilityAttr(conv_node->GetOpDesc());
  ge::NodePtr origin_conv_node = conv_node;

  FE_LOGD("convnode_name = %s type = %s", conv_node->GetName().c_str(), conv_node->GetType().c_str());
  if (conv_node->GetType() == MERGE) {
    FE_LOGD("head node name = %s type = %s is merge not do with",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
    return NOT_CHANGED;
  }

  uint32_t ret = IsCubeOpType(conv_node);
  if (ret == 0) {
    FE_LOGD("head node name = %s type = %s",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
    return NOT_CHANGED;
  } else if (ret == REPLACE_MERGE_FLAG) {
    conv_node = GetMergeNodeWithCubeNode(conv_node);
    if (conv_node == nullptr) {
      FE_LOGD("head node get merge with empty outnode");
      return NOT_CHANGED;
    }
    FE_LOGD("head node has replaced with merge node name = %s type = %s",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
  }
  FE_LOGD("Fusion 2");
  FixPipeNodeInfo cur_head_info(conv_node, origin_conv_node);
  cur_head_info.SetIsHeadNode(true);
  ge::ComputeGraphPtr graph_ptr = conv_node->GetOwnerComputeGraph();
  FE_CHECK(graph_ptr == nullptr, REPORT_FE_ERROR("Owner graph of cur node %s is null.",
           conv_node->GetName().c_str()), return FAILED);
  cycle_detector_ = nullptr;
  cycle_detector_ = graph_ptr->TryGetExtAttr("cycle_detector", cycle_detector_);
  if (cycle_detector_ == nullptr) {
    FE_TIMECOST_START(CreateCycleDetector);
    cycle_detector_ = ge::GraphUtils::CreateSharedCycleDetector(graph_ptr);
    FE_CHECK(cycle_detector_ == nullptr,
             REPORT_FE_ERROR("[GraphOpt][FixpipePss][Fusion] cycle_detector_ is nullptr."), return FAILED);
    graph_ptr->SetExtAttr("cycle_detector", cycle_detector_);
    FE_TIMECOST_END_LOGI(CreateCycleDetector, "FixPipePass.CreateCycleDetector");
  }
  GenerateMatchedPasses(cur_head_info, new_nodes);
  ModfiyMatchedPasses();
  ClearOutputAnchorMap();
  for (auto &pass : m_matchpasses_) {
    FE_LOGD("Fusion 3 matchedpass passid = %d", pass.pass_index);
    for (auto &node : pass.m_opnodes) {
      FE_LOGD("Fusion 3 node_name = %s type = %s", node.GetNode()->GetName().c_str(),
              node.GetNode()->GetType().c_str());
      RecordOutputAnchorMap(node.GetNode());
    }
  }
  FE_LOGD("Fusion 4");
  Status res = FusionImpl(cur_head_info, graph, new_nodes);
  for (auto &node : not_support_fixpipe_fusion_nodes_) {
    auto op_desc = node->GetOpDesc();
    if (op_desc->HasAttr(kNotSupportFixpipeFusion)) {
      (void)node->GetOpDesc()->DelAttr(kNotSupportFixpipeFusion);
    }
  }
  return res;
}

FixPipeAddInputPtr FixPipePass::AddInputStrategy(const FixPipePassInfo &match_pass,
                                                 FixPipeFunctionParamPtr funtcparam) {
  switch (funtcparam->GetParaIndex()) {
    case FIXPIPE_INPUT_2_INDEX:  // quant_scale0
      return AddInput2Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_3_INDEX:  // relu_weight_0
      return AddInput3Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_4_INDEX:  // clip_value_0
      return AddInput4Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_5_INDEX:  // quant_scale1
      return AddInput5Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_6_INDEX:  // relu_weight_1
      return AddInput6Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_7_INDEX:  // clip_value_1
      return AddInput7Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_8_INDEX:  // eltwise+antiquant
      return AddInput8Strategy(match_pass, funtcparam);
    case FIXPIPE_INPUT_9_INDEX:  // eltwise+antiquant
      return AddInput9Strategy(match_pass, funtcparam);
    default:
      return nullptr;
  }
}

FixPipeAddInputPtr FixPipePass::AddInputSingleUnitStrategy(const FixPipePassInfo &match_pass,
                                                           FixPipeFunctionParamPtr funtcparam,
                                                           const std::string &first_unitname) {
  FE_LOGD("AddInputSingleUnitStrategy funtcparam->GetInputName = %s inputdex = %d first_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(), first_unitname.c_str());
  std::string strategy_key = "DEFAULT";
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() == first_unitname) {
      funtcparam->SetFirstIndex(idx);
      funtcparam->SetSecondIndex(idx);
      FE_LOGD("first_index = %d firstname = %s second_index = %d secondname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" + tofuzednode.GetNode()->GetType();
      break;
    }
  }
  FE_LOGD("AddInputSingleUnitStrategy strategy key is [%s].", strategy_key.c_str());
  auto iter = m_opmaps_.find(strategy_key);
  if (iter != m_opmaps_.end()) {
    return iter->second;
  }
  FE_LOGD("AddInputSingleUnitStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixPipePass::AddInputAntiStrategy(const FixPipePassInfo &match_pass,
                                                     FixPipeFunctionParamPtr funtcparam,
                                                     const std::string &first_unitname) {
  FE_LOGD("AddInputAntiStrategy funtcparam->GetInputName = %s inputdex = %d first_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(), first_unitname.c_str());
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() != first_unitname) {
      continue;
    }
    for (auto &in_nodes_dataanchor : tofuzednode.GetNode()->GetAllInDataAnchors()) {
      if (in_nodes_dataanchor == nullptr) {
        REPORT_FE_ERROR("[GraphOpt][FixpipePss][AddInputAntiStrategy] node [%s] ",
                        tofuzednode.GetNode()->GetName().c_str());
        continue;
      }
      auto peer_anchor = in_nodes_dataanchor->GetPeerOutAnchor();
      if (peer_anchor == nullptr) {
        continue;
      }
      auto inputfather_node = peer_anchor->GetOwnerNode();
      if (IsNodeInPass(match_pass.m_opnodes, inputfather_node)) {
        continue;
      }
      if (inputfather_node->GetType() != ASCENDANTIQUANT) {
        continue;
      }
      float scale_tmp = 0.0;
      if (!ge::AttrUtils::GetFloat(inputfather_node->GetOpDesc(), ATTR_SCALE, scale_tmp)) {
        FE_LOGW("Get scale attr of quant node[%s] failed!", inputfather_node->GetName().c_str());
        return m_opmaps_["DEFAULT"];
      }
      float offset_a = 0.0f;
      (void)ge::AttrUtils::GetFloat(inputfather_node->GetOpDesc(), ATTR_OFFSET, offset_a);
      funtcparam->SetFirstIndex(idx);
      funtcparam->SetSecondIndex(idx);
      funtcparam->SetDataType(inputfather_node->GetOpDesc()->MutableInputDesc(0)->GetDataType());
      (void)ge::AttrUtils::SetFloat(tofuzednode.GetNode()->GetOpDesc(), ATTR_OFFSET, offset_a);
      (void)ge::AttrUtils::SetFloat(tofuzednode.GetNode()->GetOpDesc(), ATTR_SCALE, scale_tmp);
      FE_LOGD("first_index = %d firstname = %s second_index = %d secondname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      return m_opmaps_[funtcparam->GetInputName() + ":" + inputfather_node->GetType()];
    }
  }
  FE_LOGD("AddInputAntiStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixPipePass::AddInputTwoUnitStrategy(const FixPipePassInfo &match_pass,
                                                        FixPipeFunctionParamPtr funtcparam,
                                                        const std::string &first_unitname,
                                                        const std::string &second_unitname) {
  FE_LOGD("AddInputTwoUnitStrategy input name = %s input indexdex = %d first_unitname = %s second_unitname = %s",
          funtcparam->GetInputName().c_str(), funtcparam->GetParaIndex(),
          first_unitname.c_str(), second_unitname.c_str());
  bool has_first_unit = false;
  bool has_second_unit = false;
  for (size_t idx = 1; idx < match_pass.m_opnodes.size(); idx++) {
    auto tofuzednode = match_pass.m_opnodes[idx];
    if (tofuzednode.GetBelongUnitType() == first_unitname) {
      funtcparam->SetFirstIndex(idx);
      has_first_unit = true;
    }
    if (tofuzednode.GetBelongUnitType() == second_unitname) {
      funtcparam->SetSecondIndex(idx);
      has_second_unit = true;
    }
  }
  std::string strategy_key = "DEFAULT";
  if (has_second_unit) {
    if (has_first_unit) {
      FE_LOGD("1.first_index = %d second_index = %d firstname = %ssecondname = %s", funtcparam->GetFirstIndex(),
              funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType() + "_" +
                     match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType();
    } else {
      funtcparam->SetFirstIndex(funtcparam->GetSecondIndex());
      FE_LOGD("2.second_index = %d secondname = %s", funtcparam->GetSecondIndex(),
              match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetSecondIndex()].GetNode()->GetType();
    }
  } else {
    if (has_first_unit) {
      funtcparam->SetSecondIndex(funtcparam->GetFirstIndex());
      FE_LOGD("3.first_index = %d firstname = %s", funtcparam->GetFirstIndex(),
              match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType().c_str());
      strategy_key = funtcparam->GetInputName() + ":" +
                     match_pass.m_opnodes[funtcparam->GetFirstIndex()].GetNode()->GetType();
    }
  }
  FE_LOGD("AddInputTwoUnitStrategy strategy key is [%s]", strategy_key.c_str());
  auto iter = m_opmaps_.find(strategy_key);
  if (iter != m_opmaps_.end()) {
    return iter->second;
  }
  FE_LOGD("AddInputTwoUnitStrategy default");
  return m_opmaps_["DEFAULT"];
}

FixPipeAddInputPtr FixPipePass::AddInput2Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(QUANTSCALE0INPUT);
  funtcparam->SetDataType(ge::DT_UINT64);
  if (PlatformUtils::Instance().GetIsaArchVersion() == ISAArchVersion::EN_ISA_ARCH_V350) {
    return AddInputTwoUnitStrategy(match_pass, funtcparam, PRECONVUNIT, PREACTUNIT);
  } else {
    return AddInputSingleUnitStrategy(match_pass, funtcparam, PRECONVUNIT);
  }
}

FixPipeAddInputPtr FixPipePass::AddInput3Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(RELUWEIGHT0INPUT);
  funtcparam->SetDataType(ge::DT_FLOAT);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, PRECONVUNIT, PREACTUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput4Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(CLIPVALUE0INPUT);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, PRECONVUNIT, PREACTUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput5Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(QUANTSCALE1INPUT);
  funtcparam->SetDataType(ge::DT_UINT64);
  return AddInputSingleUnitStrategy(match_pass, funtcparam, POSTQUANTUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput6Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(RELUWEIGHT1INPUT);
  funtcparam->SetDataType(ge::DT_FLOAT);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, POSTACTUNIT, POSTQUANTUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput7Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(CLIPVALUE1INPUT);
  funtcparam->SetDataType(ge::DT_FLOAT16);
  return AddInputTwoUnitStrategy(match_pass, funtcparam, POSTACTUNIT, POSTQUANTUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput8Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(ANTIQUANTSACALEINPUT);
  funtcparam->SetDataType(ge::DT_FLOAT16);
  return AddInputAntiStrategy(match_pass, funtcparam, POSTELTWISEUNIT);
}

FixPipeAddInputPtr FixPipePass::AddInput9Strategy(const FixPipePassInfo &match_pass,
                                                  FixPipeFunctionParamPtr funtcparam) {
  funtcparam->SetInputName(ANTIQUANTOFFSETINPUT);
  return AddInputAntiStrategy(match_pass, funtcparam, POSTELTWISEUNIT);
}

REG_PASS(FIXPIPE_PASS_NAME, SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         FixPipePass, NEED_SORT | SINGLE_SCENE_OPEN | FE_PASS | FORBIDDEN_CLOSE);
}  // namespace fe
