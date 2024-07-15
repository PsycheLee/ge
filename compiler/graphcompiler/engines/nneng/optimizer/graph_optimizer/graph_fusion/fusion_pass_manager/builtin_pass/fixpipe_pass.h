/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_PASS_H_

#include <map>
#include <queue>
#include <stack>
#include <string>
#include <set>
#include <unordered_set>
#include <vector>

#include "common/fe_log.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/ge_tensor.h"
#include "graph/utils/graph_utils.h"
#include "graph/range_vistor.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/cycle_detector.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_addinputstrategy.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_common.h"

namespace fe {
struct FixpipeMatchParams {
  stack<FixPipeNodeInfo> cur_pass;
  stack<uint32_t> cur_index;
  std::vector<ge::NodePtr> &new_nodes;
  uint64_t fixpipe_index;
  explicit FixpipeMatchParams(std::vector<ge::NodePtr> &new_nodes_param)
      : new_nodes(new_nodes_param), fixpipe_index(0) {}
};

class FixPipePass : public PatternFusionBasePass {
 public:
  void ClearPasses();
  bool ReadConfig(const bool &skip_trans);
  Status GenerateMatchedPasses(FixPipeNodeInfo &conv_node, std::vector<ge::NodePtr> &new_nodes);
  Status ModfiyMatchedPasses();

  std::vector<FixPipePassInfo> m_matchpasses_;
  std::vector<ge::NodePtr> not_support_fixpipe_fusion_nodes_;
  std::set<ge::NodePtr> m_toantiquantnodes_;
  std::vector<FixPipeUnit> m_idxtonodetypes_;
  std::map<std::string, FixPipeAddInputPtr> m_opmaps_;
  std::map<std::string, uint32_t> unitmapindex_;
  ge::CycleDetectorSharedPtr cycle_detector_ = nullptr;
 protected:
  Status CheckSupport(ge::NodePtr &conv_node) const;
  std::vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) override;

 private:
  bool JudgeCachePass(const FixPipeNodeInfo &node, stack<uint32_t> &index, uint32_t &ret_index) const;
  bool CheckMatmulNotSupport(const ge::NodePtr &conv_node) const;
  bool CheckConv3DNotSupport(const ge::NodePtr &conv_node) const;
  Status JudgeIsMatch(const FixPipeNodeInfo &node, stack<uint32_t> &cur_index, uint32_t &ret_index) const;
  void GenerateMatchedPassesFromStack(const stack<FixPipeNodeInfo> &cur_pass,
                                      const uint32_t &pass_index, const uint32_t &cur_index);
  bool IsInWhitelist(const FixPipeNodeInfo &node) const;
  bool GetNodeIndex(const FixPipeNodeInfo &node, const uint32_t &index) const;
  void GetFusionNodes(const stack<FixPipeNodeInfo> &cur_pass, std::vector<ge::NodePtr> &fusion_nodes) const;
  std::string GetCubeType(const stack<FixPipeNodeInfo> &cur_pass) const;
  std::string GetMergeInputNodeType(const ge::NodePtr &merge_node) const;
  void GenerateMatchedPassesImpl(FixPipeNodeInfo &node, FixpipeMatchParams &fp_mch_params);
  void ChangeOrInsertPass(FixPipePassInfo &tmp_pass);
  uint32_t GetUnitIndex(const FixPipePassInfo &fixpipe_pass, const FixPipeNodeInfo &fixpipe_node);
  Status ModfiyMatchedPasseSecRound();
  void GenerateSinglePass(ge::NodePtr &cube_node,
                          std::vector<std::vector<ge::NodePtr>> &matched_pass,
                          std::unordered_set<ge::NodePtr> &fixpipe_nodes) const;
  void GeneratePass(ge::NodePtr &cube_node, ge::NodePtr &branch_node,
                    std::vector<std::vector<ge::NodePtr>> &matched_pass,
                    std::unordered_set<ge::NodePtr> &fixpipe_nodes) const;
  void GenerateFixpipePasses(std::vector<std::vector<ge::NodePtr>> &matched_pass,
                             std::map<ge::NodePtr, FixPipeNodeInfo> &fixpipe_info);
  Status FiltrNodeStrategy(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForTransData(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForRelu(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForCast(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForEltWise(const FixPipeNodeInfo &node) const;
  Status FiltrNodeStrategyForQuant(const FixPipeNodeInfo &cur_node, const FixPipeNodeInfo &prenode) const;
  bool IsConfictWithSkipConfig(std::stack<uint32_t> index, const uint32_t &ret_index) const;
  bool IsConfictWithSkipConfig(const std::vector<uint32_t> &index, const uint32_t &ret_index) const;
  bool IsConfictWithSkipConfig(const FixPipePassInfo &cur_pass, const uint32_t &ret_index) const;
  std::string GetEltWiseType(const FixPipeNodeInfo &node) const;
  bool PreCachePass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const;
  bool PreMatchAcorrdingToPass(const FixPipePassInfo &cur_pass, const FixPipeNodeInfo &node) const;
  Status RelinkOpEdges(FixPipeNodeInfo &head_node,
                       const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode);
  bool IsNodeInPass(const std::vector<FixPipeNodeInfo> &fixednodeids, const ge::NodePtr input_node) const;
  ge::NodePtr CreateFixpipeNode(const FixPipePassInfo &match_pass, const FixPipeNodeInfo &head_node,
                                ge::ComputeGraph &graph) const;
  bool NeedToCutPass(FixPipePassInfo &m_pass) const;
  Status AddInputs(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                   ge::NodePtr fixpipenode, std::vector<ge::NodePtr> &new_nodes);
  Status AddInputDesc(ge::OpDescPtr cur_new_fixpipeopdesc) const;
  Status RelinkHeadEdges(FixPipeNodeInfo &head_node, FixPipeNodeInfo &fixpipeenhancenode) const;
  Status RelinkOutputEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode) const;
  Status RelinkEltWiseEdges(const FixPipePassInfo &match_pass, FixPipeNodeInfo &fixpipeenhancenode);
  Status RelinkEltWiseEdgesImpl(const FixPipePassInfo &match_pass, FixPipeNodeInfo &tofuzednode,
                                FixPipeNodeInfo &fixpipeenhancenode);
  Status RelinkOtherEltWiseEdges(ge::OutDataAnchorPtr peer_anchor, const FixPipeNodeInfo &tofuzednode,
                                 FixPipeNodeInfo &fixpipeenhancenode, ge::NodePtr inputfather_node) const;
  Status RelinkAntiEltWiseEdges(ge::NodePtr inputfather_node, const FixPipeNodeInfo &tofuzednode,
                                FixPipeNodeInfo &fixpipeenhancenode);
  Status DeleteToFusedNodeEdge(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                               std::set<ge::NodePtr> &todeletenode) const;
  Status DeleteNode(const std::set<ge::NodePtr> &todeletenode);
  Status Init();
  Status InitInput2();
  Status InitInput3();
  Status InitInput4();
  Status InitInput5();
  Status InitInput6();
  Status InitInput7();
  Status InitInput8();
  Status InitInput9();
  Status InitInputDefault();
  FixPipeAddInputPtr AddInputStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput2Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput3Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput4Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput5Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput6Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput7Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput8Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInput9Strategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam);
  FixPipeAddInputPtr AddInputAntiStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                          const std::string &first_unitname);
  FixPipeAddInputPtr AddInputSingleUnitStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                                const std::string &first_unitname);
  FixPipeAddInputPtr AddInputTwoUnitStrategy(const FixPipePassInfo &match_pass, FixPipeFunctionParamPtr funtcparam,
                                             const std::string &first_unitname,
                                             const std::string &second_unitname);
  Status FusionImpl(FixPipeNodeInfo &head_node, ge::ComputeGraph &graph, std::vector<ge::NodePtr> &new_nodes);
  void CollectSwitchMergeNodes(const ge::NodePtr &cube_node, std::vector<ge::NodePtr> &fixpipe_nodes) const;
  void CollectFixpipe(const ge::NodePtr &cube_node, std::vector<ge::NodePtr> &fixpipe_nodes) const;
  void CommonCollectFixpipeRelativeNodes(const ge::NodePtr &node,
                                         std::vector<ge::NodePtr> &fixpipe_nodes) const;
  void SetFixpipeRealtiveNodeScopeId(const ge::NodePtr &node) const;
  void UpdateCycleDetection(const ge::NodePtr &fixpipe_node, const std::vector<ge::NodePtr> &original_nodes);

  template <typename... Args>
  void PrintNodeFilterReason(const FixPipeNodeInfo &node, const Args &...args) const;

  Status CheckEltWiseShapeIsSame(const FixPipeNodeInfo &node, const ge::GeTensorDescPtr &input_desc0,
                                 const ge::GeTensorDescPtr &input_desc1) const;
};
}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_PASS_H_
