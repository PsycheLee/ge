/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_

#include <map>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/fe_log.h"
#include "fixpipe_common.h"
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

namespace fe {
using std::queue;
using std::set;
using std::unordered_set;
class FixPipeAddInputBase {
 public:
  FixPipeAddInputBase(){};
  virtual Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                            const FixPipeFunctionParamPtr &functpara, std::vector<ge::NodePtr> &new_nodes) const {
    (void)graph;
    (void)match_pass;
    (void)functpara;
    (void)new_nodes;
    return SUCCESS;
  }
  template <typename T>
  Status UpdateSalarInput(ge::GeTensorDescPtr tensor_desc, T value, ge::GeTensorPtr tensornode,
                          const ge::DataType &data_type) const;
  template <typename T>
  Status CreateAndUpdateSalarInput(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara, T value,
                                   const ge::DataType &data_type, std::vector<ge::NodePtr> &new_nodes) const;
  Status CreateScalarInputNode(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                               const ge::NodePtr &first_node, const int64_t input_strategy) const;
  void SetClipValue6(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                     ge::DataType dst_datatype, std::vector<ge::NodePtr> &new_nodes) const;
  Status CloneVectorInput(ge::ComputeGraph &graph,
                          const FixPipeNodeInfo &tofuzednode,
                          const FixPipeFunctionParamPtr &functpara,
                          std::vector<ge::NodePtr> &new_nodes) const;
  Status CreateAndUpdateVectorMulsInput(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                                        const FixPipeNodeInfo &postfuzednode, const FixPipeNodeInfo &tofuzednode,
                                        std::vector<ge::NodePtr> &new_nodes) const;
  Status CreateNewDataNodeDirect(ge::ComputeGraph &graph, ge::GeTensorDescPtr tensor_desc, ge::GeTensorPtr tensornode,
                                 const FixPipeFunctionParamPtr &functpara) const;
  ge::NodePtr CreateNewDataNodeOnly(ge::ComputeGraph &graph, ge::GeTensorDescPtr tensor_desc,
                                    ge::GeTensorPtr tensornode, const std::string &op_name) const;
  ge::NodePtr GetQuantScaleOffset(const FixPipePassInfo &match_pass,
                                  const uint32_t &index,
                                  float &scale, float &offset) const;
  Status CreateAndRelinkCastNode(ge::ComputeGraph &graph,
                                 const ge::NodePtr &inputnode,
                                 const ge::NodePtr &outputnode,
                                 const int &input_index,
                                 std::vector<ge::NodePtr> &new_nodes) const;
  template <typename T>
  Status CreateAndUpdateVectorMulScalarInput(ge::ComputeGraph &graph, const FixPipeFunctionParamPtr &functpara,
                                             const FixPipeNodeInfo &prefuzednode, const T &value,
                                             std::vector<ge::NodePtr> &new_nodes) const;
  static bool IsScalar(const ge::GeShape &origin_shape);

  static ge::OpDescPtr CreateQuantScaleOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                              const ge::OpDescPtr &post_op_desc, const ge::OpDescPtr &input2_op_desc);
  ge::OpDescPtr CreateVectorMulsOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                       const ge::OpDescPtr &post_op_desc) const;
  static ge::OpDescPtr CreateVectorMulScalarOpDesc(const std::string &op_name, const ge::OpDescPtr &pre_op_desc,
                                                   const ge::OpDescPtr &post_op_desc, const ge::DataType &data_type);
  Status DoWithClipReluInputWithSingleRelu6(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                                            const FixPipeFunctionParamPtr &functpara,
                                            std::vector<ge::NodePtr> &new_nodes) const;
  static void GetShapeAfterExpandDims(const ge::GeTensorDescPtr &tensor_desc, ge::GeShape &shape);
  static bool CanShapeBroadcast(const ge::GeShape &shape1, const ge::GeShape &shape2);
  static bool CanBroadcast(const ge::GeTensorDescPtr &tensor_desc1,
                           const ge::GeTensorDescPtr &tensor_desc2);
  static ge::GeShape GetBroadcastShape(const ge::GeShape &shape1, const ge::GeShape &shape2);
  static uint32_t IsSameShape(const ge::GeTensorDescPtr &tensor_desc1, const ge::GeTensorDescPtr &tensor_desc2);
  Status UpdateVectorMulsOutputTensorDesc(const ge::GeTensorDescPtr &prenode_inputdesc,
                                          const ge::GeTensorDescPtr &postnode_inputdesc,
                                          ge::GeTensorDesc &out_tensor_desc) const;
  virtual ~FixPipeAddInputBase() {}
};

using FixPipeAddInputPtr = std::shared_ptr<FixPipeAddInputBase>;

class FixPipeAddInputStrategy21 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy22 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy23 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy24 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy25 : public FixPipeAddInputBase {
public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
  static void UpdatePostNodeShape(const ge::NodePtr &pre_node, const ge::NodePtr &post_node);
  static void UpdateQuantScaleNodeShape(const ge::NodePtr &quant_scale_node);
};

class AddInputStrategyDequntLut : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy31 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy32 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy33 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy34 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy35 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy36 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy37 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy38 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy41 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy42 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy43 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy44 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy51 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy52 : public FixPipeAddInputBase {
public:
    Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                      const FixPipeFunctionParamPtr &functpara,
                      std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy61 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy62 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy63 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy64 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy71 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy72 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy81 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategy91 : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};

class FixPipeAddInputStrategyDefault : public FixPipeAddInputBase {
 public:
  Status DoAddInput(ge::ComputeGraph &graph, const FixPipePassInfo &match_pass,
                    const FixPipeFunctionParamPtr &functpara,
                    std::vector<ge::NodePtr> &new_nodes) const override;
};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_ADDINPUTSTRATEGY_H_
