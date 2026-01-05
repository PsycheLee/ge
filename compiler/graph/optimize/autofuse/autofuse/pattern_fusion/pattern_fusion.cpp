/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "utils/auto_fuse_config.h"
#include "utils/autofuse_attrs.h"

#include "decompose_large_const_pass.h"
#include "flatten_concat_pass.h"
#include "flatten_split_pass.h"
#include "cascade_reshape_remove_pass.h"
#include "redundant_slice_remove_pass.h"
#include "gather_forward_fusion_pass.h"
#include "pad_slice_optimize_pass.h"
#include "pattern_fusion.h"

namespace ge {

graphStatus PatternFusion::RunAllPatternFusion(const ComputeGraphPtr &graph) const {
  GE_ASSERT_GRAPH_SUCCESS(PadSliceOptimizePass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(RedundantSliceRemovePass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(CascadeReshapeRemovePass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(FlattenConcatPass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(FlattenSplitPass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(GatherForwardFusionPass().Run(graph));
  GE_ASSERT_GRAPH_SUCCESS(DecomposeLargeConstPass::Run(graph));
  return GRAPH_SUCCESS;
}
}  // namespace ge
