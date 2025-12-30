/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SLICE_SPLIT_FUSION_STRATEGY_H
#define SLICE_SPLIT_FUSION_STRATEGY_H

#include "can_fuse/strategy/fusion_strategy.h"
namespace ge {
class SliceSplitFusionStrategy : public FusionStrategy {
public:
  SliceSplitFusionStrategy() = default;

  ~SliceSplitFusionStrategy() override = default;

  SliceSplitFusionStrategy(const SliceSplitFusionStrategy &) = delete;
  SliceSplitFusionStrategy &operator=(const SliceSplitFusionStrategy &) = delete;

  // 检查两个节点是否可以融合
  bool CanFuse(const NodePtr &node1, const NodePtr &node2) override;

  // 检查是否是和node2中的slice节点融合
  bool CanNotMergeSlice(const NodePtr &node1, const NodePtr &node2) const;
};
}
#endif //SLICE_SPLIT_FUSION_STRATEGY_H