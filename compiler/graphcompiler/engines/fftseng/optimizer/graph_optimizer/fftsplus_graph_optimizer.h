/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_FFTSPLUS_GRAPH_OPTIMIZER_H_
#define FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_FFTSPLUS_GRAPH_OPTIMIZER_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <thread>
#include <unordered_set>
#include "inc/ffts_utils.h"
#include "common/sgt_slice_type.h"
#include "inc/ffts_type.h"
#include "inc/ffts_error_codes.h"
#include "graph_tuner/graph_tuner_errorcode.h"
#include "graph/compute_graph.h"
#include "common/optimizer/graph_optimizer.h"
#include "common/optimizer/graph_optimizer_types.h"
#include "common/util/error_manager/error_manager.h"
#include "common/ffts_plugin_manager.h"
#include "common/graph_comm.h"


namespace ffts {
using FFTSOptimizerFunc = std::function<tune::Status(ge::ComputeGraph &, std::string &, bool, uint32_t &)>;
using SubGraphNodeMap = std::map<uint32_t, std::pair<std::vector<ge::NodePtr>, std::unordered_set<ge::NodePtr>>>;
using WindowSizeOptimizeFunc = std::function<tune::Status(const ge::ComputeGraph &)>;
using PluginManagerPtr = std::shared_ptr<PluginManager>;
struct EdgeLists {
  vector<fe::FusionDataFlow> input_edge_list;
  vector<fe::FusionDataFlow> output_edge_list;
  vector<fe::FusionDataFlow> input_ctrl_edge_list;
  vector<fe::FusionDataFlow> output_ctrl_edge_list;
};

Status CheckIfUnknownSubGraph(ge::ComputeGraph& graph, bool &unknown_flag);
bool IsFullStaticInDynamicGraph(bool unknown_flag, const std::vector<ge::NodePtr> &node_vec);

class FFTSPlusGraphOptimizer : public ge::GraphOptimizer {
 public:
  FFTSPlusGraphOptimizer();
  ~FFTSPlusGraphOptimizer() override;

  /**
   * @ingroup ffts
   * @brief prohibit copy and assign construct
   */
  FFTSPlusGraphOptimizer(const FFTSPlusGraphOptimizer&) = delete;
  FFTSPlusGraphOptimizer& operator=(const FFTSPlusGraphOptimizer&) = delete;

  /*
   *  @ingroup ffts
   *  @brief   initialize graph optimizer
   *  @param   [in] options
   *  @return  SUCCESS or FAILED
   */
  Status Initialize(const std::map<std::string, std::string>& options,
                    ge::OptimizeUtility *const optimize_utility) override;

  /*
   *  @ingroup ffts
   *  @brief   close graph optimizer
   *  @return  SUCCESS or FAILED
   */
  Status Finalize() override;

  /*
   *  @ingroup ffts
   *  @brief   optimize original graph
   *  @param   [in|out] graph  compute graph
   *  @return  SUCCESS or FAILED
   */
  Status OptimizeOriginalGraph(ge::ComputeGraph& graph) override;

  /*
   *  @ingroup ffts
   *  @brief   optimize fused graph
   *  @param   [in|out] graph   compute graph
   *  @return  SUCCESS or FAILED
   */
  Status OptimizeFusedGraph(ge::ComputeGraph& graph) override;

  /*
   *  @ingroup ffts
   *  @brief   get attribute of graph optimizer
   *  @param   [in|out] attrs
   *  @return  SUCCESS or FAILED
   */
  Status GetAttributes(ge::GraphOptimizerAttribute& attrs) const override;

  Status OptimizeWholeGraph(ge::ComputeGraph& graph) override;

    /*
   *  @ingroup ffts
   *  @brief   optimize complete graph
   *  @param   [in|out] graph   compute graph
   *  @return  SUCCESS or FAILED
   */
  Status OptimizeGraphBeforeBuild(ge::ComputeGraph& graph) override;

 private:
  Status TransSubGraphToFunctionOp(ge::ComputeGraph& graph);
  Status GetSubGraphNodes(const ge::ComputeGraph &graph, SubGraphNodeMap &node_map) const;
  ge::OpDescPtr CreateFunctionOp(vector<ge::NodePtr> &node_vec) const ;
  Status CreateFunctionOpSubGraph(ge::NodePtr &function_node,
                                  std::vector<ge::NodePtr> &node_vec,
                                  EdgeLists &el,
                                  std::shared_ptr<fe::GraphComm> &graph_comm_ptr);
  
  Status TransSingleSubGraph(ge::ComputeGraph &graph, std::vector<ge::NodePtr> &node_vec,
                             std::unordered_set<ge::NodePtr> &node_set,
                             std::shared_ptr<fe::GraphComm> &graph_comm_ptr, ge::NodePtr &part_node);
  
  Status PostSubGraph(ge::ComputeGraph& graph);
  Status CacheOptionJudge(ge::ComputeGraph& graph) const;
  void GetSliceInfo(ge::ComputeGraph &graph) const;
  void JudgeThreadTensorAlignedAndAlarm(ge::NodePtr &node, vector<vector<vector<DimRange>>> &tensor_slice,
                                        const bool &is_input) const;
  ThreadSliceMapPtr GetSliceInfoFromJson(const ge::OpDescPtr &op_desc_ptr) const;
  Status InitLibPath();
  Status ConvertPartitionCalledOp(ge::ComputeGraph& graph);
  Status UnfoldPartitionCalledOp(ge::ComputeGraph& graph);
  bool JudgeSubGraphFftsMode(ge::ComputeGraph& graph) const;
  WindowSizeOptimizeFunc GetWindowSizeOptimizeFunc() {return window_size_optimize_;}
  Status UpdateDyNodeAxis(ge::NodePtr node);
  Status MakeupSingleopsToFunctionOp(ge::ComputeGraph& graph);
 private:
  PluginManagerPtr lx_fusion_plugin_ffts_plus_;
  FFTSOptimizerFunc FFTSOptimizer_{nullptr};
  ge::GraphOptimizerAttribute graph_optimizer_attr_;
  std::shared_ptr<fe::GraphComm> graph_comm_ptr_;
  size_t sgt_graph_index_{0};
  std::string lib_path_;
  bool init_flag_;
  thread_local static bool sta_in_dy_flag_;
  std::shared_ptr<std::mutex> ffts_lock_ptr_;
  WindowSizeOptimizeFunc window_size_optimize_{nullptr};
};
}  // namespace ffts
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_FFTS_GRAPH_OPTIMIZER_H_
