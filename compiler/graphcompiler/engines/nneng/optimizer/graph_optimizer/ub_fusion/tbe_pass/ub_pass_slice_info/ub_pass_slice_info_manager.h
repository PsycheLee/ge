/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_UB_PASS_SLICE_INFO_UB_PASS_SLICE_INFO_MANAGER_H
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_UB_PASS_SLICE_INFO_UB_PASS_SLICE_INFO_MANAGER_H

#include <vector>
#include "common/fe_log.h"
#include "ub_pass_slice_info_base.h"
#include "common/util/op_info_util.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"

namespace fe {
class UbPassSliceInfoManager {
 public:
  static Status SetSliceInfoForFusionNodes(vector<ge::NodePtr> &fusion_nodes);

  static UbPassSliceInfoBasePtr SwitchSliceInfoPtrByPattern(const UbMatchedType &ub_matched_pattern,
                                                            const ge::NodePtr &fusion_node,
                                                            size_t &input_size);
  static bool IsHeadFusion(const ge::NodePtr &fusion_node, const vector<ge::NodePtr> &fusion_nodes);

  static bool CheckOpPatternSupport(const string &op_pattern);

  static bool CheckOpPatternSliceInfoUpdate(const string &op_pattern);

  static Status CalcSliceInfoForFusionOp(vector<ge::NodePtr> &fusion_nodes, OpCalcInfo &op_slice_info);
};
}
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_UB_PASS_SLICE_INFO_UB_PASS_SLICE_INFO_MANAGER_H
