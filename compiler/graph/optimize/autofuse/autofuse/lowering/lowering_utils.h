/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTOFUSE_UTILS_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTOFUSE_UTILS_H_
#include <sstream>
#include "ge_common/ge_api_types.h"
#include "graph/symbolizer/symbolic.h"
#include "graph/utils/op_type_utils.h"
#include "graph/node.h"
#include "graph/operator_reg.h"
#include "autofuse_frame/autofuse_frames.h"
#include "common/checker.h"
#include "common/platform_context.h"
#include "graph/compute_graph.h"
#include "ascir_ops.h"

namespace ge {

class LoweringUtils {
 public:
  static void PrintReadableAscGraph(const AscGraph &asc_graph);
  static bool IsAnyKernelBoxOversize(std::vector<loop::KernelBox> &kernel_boxes, const LoweringConfig &config);
  
  static bool IsNodeCoreNumDif(const NodePtr &node);

  static graphStatus SetAttrCoreNum(OpDescPtr &asc_desc, loop::KernelBox &kernel_box);

  static std::string GetConstructDumpGraphName(const NodePtr &node);

  static graphStatus GetOriginToReplaced(const Node *const &node, const ComputeGraphPtr &graph,
                                         std::map<const OutDataAnchor *, OutDataAnchorPtr> &origin_to_replaced);

  static std::string GetConstructDumpGraphName(const NodePtr &node);

  static graphStatus AddDataEdgesForAscNode(const NodePtr &asc_node, const std::vector<const OutDataAnchor *> &inputs,
                                            ge::OutDataAnchor *origin_output, std::set<const ge::Node *> &used_in_nodes);
}
} // namespace ge
