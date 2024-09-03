/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SKETCH_GEN_H_
#define SKETCH_GEN_H_

#include "graph/compute_graph.h"
#include "ascir.h"
#include "ascir_utils.h"
#include "graph/node.h"
#include "base_types.h"
#include "base_expr.h"
#include "error_code.h"
#include "log.h"
#include "parser/tuning_space.h"
#include "util/base_types_printer.h"
#include "code_printer.h"

namespace att {
   
class SketchGenerator {
public:
  SketchGenerator(const ascir::Graph &graph, TuningSpacePtr &tuning_space) : graph_(graph), tuning_space_(tuning_space) {}
  SketchGenerator() = default;
  Status GenSketch(std::string &sketch, std::string sketch_path);

private:
  void PreProcess();
  void GenBufAllocInfo(std::string &buf_alloc);
  void GenAxisRelations(std::string &axis_relation);
  void GenInputOutputInfo(std::string &input_output_info);
  Status GenNodeForLoop(ascir::NodeView &node, std::vector<int64_t> &dumped_axes, std::string &for_loop);
  Status GenNodeInfo(ascir::NodeView &node, std::string &node_info);
  Status GenInputInfo(ascir::NodeView &node, std::string &input_info);
  ascir::Graph graph_;
  std::map<int64_t, ascir::Axis> axes_info_; 
  std::map<size_t, ge::NodePtr> exc_order_node_; 
  std::map<std::string, NodeInfo> node_info_map_;
  std::map<int32_t, ContainerPtr> container_id_map_;
  std::map<std::string, SubAxisPtr> sub_axis_map_;
  std::map<SubAxisPtr, std::vector<SubAxisPtr>> split_relation_map_;
  std::map<SubAxisPtr, std::vector<SubAxisPtr>> merge_relation_map_;
  std::vector<SubAxisPtr> orig_axes_;
  TuningSpacePtr tuning_space_;
  CodePrinter sketch_printer_;
};
}
#endif