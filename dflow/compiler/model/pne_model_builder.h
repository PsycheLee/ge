/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_MODEL_PNE_MODEL_BUILDER_H_
#define AIR_COMPILER_PNE_MODEL_PNE_MODEL_BUILDER_H_

#include <vector>
#include <map>
#include "dflow/compiler/pne/process_node_engine.h"
#include "graph/compute_graph.h"

namespace ge {
class PneModelBuilder {
 public:
  PneModelBuilder(ProcessNodeEngine &engine,
                  ComputeGraphPtr pne_graph,
                  const std::map<std::string, std::string> &options);
  ~PneModelBuilder();
  Status BuildModel(const std::vector<GeTensor> &inputs, PneModelPtr &pne_model);
  void SetIsNeedResetGraphId(bool is_need_reset_graph_id);

 private:
  Status AddGraph();
  Status OptimizeGraph(const std::vector<GeTensor> &inputs);
  Status BuildGraph(PneModelPtr &pne_model);

  static std::atomic<uint32_t> inner_graph_id_gen_;

  ProcessNodeEngine *engine_;
  ComputeGraphPtr pne_graph_;
  bool is_need_reset_graph_id_ = false;
  const std::map<std::string, std::string> *options_;
  std::string engine_name_;
  std::vector<uint32_t> added_graph_ids_;
};
}  // namespace ge

#endif  // AIR_COMPILER_PNE_MODEL_PNE_MODEL_BUILDER_H_
