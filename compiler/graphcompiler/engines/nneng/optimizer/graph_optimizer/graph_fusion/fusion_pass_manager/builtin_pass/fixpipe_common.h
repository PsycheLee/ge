/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_COMMON_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_COMMON_H_
#include <map>
#include <queue>
#include <stack>
#include <string>
#include <unordered_set>
#include <vector>
#include "common/fe_log.h"
#include "common/graph/fe_graph_utils.h"
#include "common/util/op_info_util.h"
#include "fusion_rule_manager/fusion_cycle_detector.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/range_vistor.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"
#include "platform/platform_info.h"
namespace fe {
using std::queue;
using std::set;
using std::unordered_set;
extern const std::string kFixpipePassName;
extern const std::string kPatternConv;
extern const std::string kPatternRelu;
extern const std::string kPatternQuant;
extern const std::string kConv2DBackpropInputD;
extern const std::string kConv2DBackpropFilterD;
extern const std::string kConv3D;
extern const std::string kConv3DBackpropInputD;
extern const std::string kConv3DTransposeD;
extern const std::string kDepthwiseConv2D;
extern const std::string kMatMul;
extern const std::string kMatMulV2;
extern const std::string kBatchMatMulV2;
extern const std::string kDepthwiseConv2DBackpropFilterD;
extern const std::string kDepthwiseConv2DBackpropInputD;
extern const std::string kMerge;
extern const std::string kAscendDequant;
extern const std::string kAscendQuant;
extern const std::string kAscendAntiQuant;
extern const std::string kAdd;
extern const std::string kSub;
extern const std::string kLeakyRelu;
extern const std::string kPRelu;
extern const std::string kSigmoid;
extern const std::string kElu;
extern const std::string kTanh;
extern const std::string kFixPipe;
extern const std::string kFusionOpList;
extern const std::string kUnitList;
extern const std::string kEltwiseMode;
extern const std::string kCubeUnit;
extern const std::string kRreConv;
extern const std::string kRreAct;
extern const std::string kPostEltwise;
extern const std::string kPostAct;
extern const std::string kPostQuant;
extern const std::string kPostTransform;
extern const std::string kAttrScale;
extern const std::string kAttrNeedJudgeDtype;
extern const std::string kAttrEltwiseMode;
extern const std::string kAttrFakeCubeNode;
extern const size_t kFixpipeNodeLimited;
extern const size_t kPassMinSize;
extern const uint32_t kPassFlag;
extern const uint32_t kMaxDepth;
extern const uint32_t kEltMaxDepth;
extern const float kRelu6Value;
extern const std::vector<std::string> kSupportFixpipeCubeTypeVec;
extern const std::unordered_set<std::string> kSupportMultipleOutputCubeSet;
extern const std::unordered_set<std::string> kMatMulSet;
extern const std::unordered_set<std::string> kAtomicWriteCubeSet;
extern const std::unordered_set<std::string> kCandidateReluTypes;
extern const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet;
extern const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap;

struct Configtype2Datatype {
  bool has_output_dtype;
  ge::DataType input_dtype;
  ge::DataType output_dtype;
};
using CONFIGDTYPE = Configtype2Datatype;

enum class FixpipeCubeType {
  NotCube = 0,
  Cube = 1,
  CubeMerge = 2
};

enum class FixpipeAbilityType {
  SupportPostEltwiseBroadcast = 0,
  SupportMultipleOutput = 1,
  UseGmAtomicAdd = 2,
  NodeCantAccess = 3,
  FixpipeAbilityTypeBottom
};

using FixpipeAbilityAttr = int64_t;
const FixpipeAbilityAttr kNoFixpipeAbility = 0x00UL;
const FixpipeAbilityAttr kSupportPostEltwiseBroadcast = 0x01UL;
const FixpipeAbilityAttr kSupportMultipleOutput = 0x02UL;
const FixpipeAbilityAttr kUseGmAtomicAdd = 0x04UL;
const FixpipeAbilityAttr kNodeCantAccess = 0x08UL;

extern const std::array<FixpipeAbilityAttr,
    static_cast<size_t>(FixpipeAbilityType::FixpipeAbilityTypeBottom)> kFixpipeAbilityAttrs;

class FixPipeUnit {
 public:
  FixPipeUnit(const std::string &m_unitname, const std::map<std::string, std::vector<CONFIGDTYPE>> &m_optypes)
      : unitname_(m_unitname), opnodes_(m_optypes) {}
  const std::map<std::string, std::vector<CONFIGDTYPE>> &GetNode() const { return opnodes_; }
  const std::string &GetName() const { return unitname_; }
  const std::vector<std::string> &GetDependsUnits() const { return dependunits_; }
  void SetDependUnits(const std::vector<std::string> &depenunits) {
    dependunits_.assign(depenunits.begin(), depenunits.end());
  }
  void SetDependUnitsIndex(const std::vector<uint32_t> &index) { dependunitsindex_.assign(index.begin(), index.end()); }
  const std::vector<uint32_t> &GetDependsUnitsIndex() const { return dependunitsindex_; }
  ~FixPipeUnit();
 private:
  std::string unitname_;
  std::vector<std::string> dependunits_;
  std::vector<uint32_t> dependunitsindex_;
  std::map<std::string, std::vector<CONFIGDTYPE>> opnodes_;
};

class FixPipeNodeInfo {
 public:
  FixPipeNodeInfo() {}
  explicit FixPipeNodeInfo(ge::NodePtr node)
      : op_kernel_(node),
        belong_unit_type_(""),
        nodeInfo_fixpipeability_(0),
        isheadnode_(false),
        cube_node_(nullptr),
        belong_unit_index_(0) {}
  FixPipeNodeInfo(const ge::NodePtr node, const ge::NodePtr cube_node)
      : op_kernel_(node),
        belong_unit_type_(""),
        nodeInfo_fixpipeability_(0),
        isheadnode_(false),
        cube_node_(cube_node),
        belong_unit_index_(0) {}
  ge::NodePtr GetNode() const { return op_kernel_; }
  const std::string &GetBelongUnitType() const { return belong_unit_type_; }
  char GetNodeFixpipeability() const { return nodeInfo_fixpipeability_; }
  bool GetIsHeadNode() const { return isheadnode_; }
  ge::NodePtr GetCubeNode() const { return cube_node_; }
  void SetBelongUnitType(const std::string &belong_unit_type) { belong_unit_type_ = belong_unit_type; }
  void SetNodeFixpipeability(char nodeInfo_fixpipeability) { nodeInfo_fixpipeability_ = nodeInfo_fixpipeability; }
  void SetIsHeadNode(bool isheadnode) { isheadnode_ = isheadnode; }
  void SetBelongUnitIndex(uint32_t belong_unit_index) { belong_unit_index_ = belong_unit_index; }
  uint32_t GetBelongUnitIndex() const { return belong_unit_index_; }
  bool operator==(const ge::NodePtr input_node) const {
    return (*(this->GetNode()) == *input_node);
  }
  ~FixPipeNodeInfo();

 private:
  ge::NodePtr op_kernel_;
  std::string belong_unit_type_;
  char nodeInfo_fixpipeability_;
  bool isheadnode_;
  ge::NodePtr cube_node_;
  uint32_t belong_unit_index_;
  std::vector<ge::NodePtr> node_tofixpipelist_;
};

struct FixpipeMatchParams {
  stack<FixPipeNodeInfo> cur_pass;
  stack<uint32_t> cur_index;
  uint64_t fixpipe_index;
  explicit FixpipeMatchParams()
      : fixpipe_index(0) {}
};

struct FixPipePassInfoData {
  std::vector<FixPipeNodeInfo> m_opnodes;
  uint32_t pass_index;
  uint32_t m_flag;
  uint32_t unit_index;
};
using FixPipePassInfo = FixPipePassInfoData;

class FixPipeNodePair {
 public:
  FixPipeNodePair(ge::NodePtr first, ge::NodePtr second) : parent_(first), child_(second) {}
  ge::NodePtr GetParent() const { return parent_; }
  ge::NodePtr GetChild() const { return child_; }
  ~FixPipeNodePair() {}

 private:
  ge::NodePtr parent_;
  ge::NodePtr child_;
};

class FixPipeFunctionParam {
 public:
  FixPipeFunctionParam(const std::string &inputname, ge::NodePtr &fixpipenode, const uint32_t &input_index)
      : inputname_(inputname),
        fixpipenode_(fixpipenode),
        inputindex_(input_index),
        firstnodeindex_(0),
        secondnodeindex_(0),
        datatype_(ge::DT_UNDEFINED),
        srcconstnode_(nullptr) {}
  void SetInputName(const std::string &inputname) { inputname_ = inputname; }
  void SetFixPipeNode(ge::NodePtr &fixpipenode) { fixpipenode_ = fixpipenode; }
  void SetInputindex(uint32_t input_index) { inputindex_ = input_index; }
  const std::string &GetInputName() const { return inputname_; }
  ge::NodePtr GetFixpipeNode() const { return fixpipenode_; }
  uint32_t GetParaIndex() const { return inputindex_; }
  void SetFirstIndex(uint32_t firstnodeindex) { firstnodeindex_ = firstnodeindex; }
  uint32_t GetFirstIndex() const { return firstnodeindex_; }
  void SetSecondIndex(uint32_t secondnodeindex) { secondnodeindex_ = secondnodeindex; }
  uint32_t GetSecondIndex() const { return secondnodeindex_; }
  void SetDataType(const ge::DataType datatype) { datatype_ = datatype; }
  ge::DataType GetDataType() const { return datatype_; }
  void SetSrcConstNode(ge::NodePtr &srcconstnode) { srcconstnode_ = srcconstnode; }
  ge::NodePtr GetSrcConstNode() const { return srcconstnode_; }
  ~FixPipeFunctionParam() {}

 private:
  std::string inputname_;
  ge::NodePtr fixpipenode_;
  uint32_t inputindex_;
  uint32_t firstnodeindex_;
  uint32_t secondnodeindex_;
  ge::DataType datatype_;
  ge::NodePtr srcconstnode_;
};
using FixPipeFunctionParamPtr = std::shared_ptr<FixPipeFunctionParam>;

class FixpipeComm {
 public:
  FixpipeComm() = default;;
  ~FixpipeComm() = default;;
  static bool ReadPlatFormConfig(const bool &skip_trans, std::vector<std::string> &unit_list,
                                 std::map<std::string, std::vector<std::string>> &depends_list,
                                 std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> &fixpipe_map);
  static Status CheckPeerOutNode(const ge::NodePtr &vectornode, const uint32_t &input_index);
  static bool CheckConstValueData(const ge::NodePtr &vectornode);
  static bool CheckIsInVector(const std::vector<FixPipeNodeInfo> &m_opnodes, const uint32_t &index = 0);
  static FixpipeCubeType GetFixpipeCubeType(const ge::NodePtr &node_ptr);
  static ge::NodePtr GetMergeNodeByCube(const ge::NodePtr &node_ptr);
  static bool CheckEltwiseCycleExist(const ge::NodePtr &cur_node,
                                     const std::shared_ptr<fe::FusionCycleDetector> &cycle_detector);
  static void SetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static void UnSetFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static bool CheckFixpipeAbilityAttr(const ge::OpDescPtr &op_desc, const FixpipeAbilityType &fixpipe_ability_type);
  static bool RemoveAnchor(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor);
  static bool HasEdge(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor);
  static bool AddEdges(const ge::AnchorPtr &outputanchor, const ge::AnchorPtr &inputanchor, const ge::NodePtr output,
                       const ge::NodePtr input);
 private:
  static ge::DataType TranFerString(const std::string &configstr);
  static CONFIGDTYPE TransFerConfig2Dtype(const std::string &configstr);
  static ge::NodePtr GetConstNode(const ge::NodePtr &vectornode, uint32_t &depth);
  static ge::NodePtr GetConstNode(const ge::NodePtr &vectornode);
  static bool JudegedataUInt64(uint8_t *data, const size_t &data_size);
  static bool JudgedataFp16(uint8_t *data, const size_t &data_size);
  template <typename T>
  static bool JudgedataImpl(uint8_t *data, const size_t &data_size);
  static bool Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type);
  static ge::NodePtr GetMergeNode(const ge::NodePtr &node_ptr);
  static bool CheckMergeInput(const ge::NodePtr &merge_node);
  static bool IsEltwiseNode(const ge::NodePtr &node);
  static bool CheckCycle(const ge::NodePtr &cur_node, const ge::Node::Vistor<ge::NodePtr> &all_nodes,
                         const std::shared_ptr<fe::FusionCycleDetector> &cycle_detector);
};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_COMMON_H_
