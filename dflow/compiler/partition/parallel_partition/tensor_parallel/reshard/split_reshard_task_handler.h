/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SPLIT_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SPLIT_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"

namespace ge {
namespace tp {
class SplitReshardTaskHandler : public DefaultReshardTaskHandler {
 protected:
  Status GetSrcAnchors(const std::vector<NodePtr> &nodes, std::vector<OutDataAnchorPtr> &src_anchors) override;
  Status AddConstantNodes(std::vector<NodePtr> &nodes) override;
  Status CreateReshardOp(OpDescPtr &split_op) override;
};
}  // namespace tp
}  // namespace ge

#endif // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SPLIT_RESHARD_TASK_HANDLER_H_
