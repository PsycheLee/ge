/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_LOCAL_REDUCE_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_LOCAL_REDUCE_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"

namespace ge {
namespace tp {
class LocalReduceReshardTaskHandler : public DefaultReshardTaskHandler {
 public:
  Status HandleReshardTask() override;

 protected:
  virtual Status CreateReshardOp(OpDescPtr &op_desc) {
    return SUCCESS;
  }

 private:
  Status CreateConstantNode(NodePtr &node) const;
  Status CreateReshardNode(const LocalReduceReshardTask &task_info, const std::vector<OutDataAnchorPtr> &src_anchors,
                           const OutDataAnchorPtr &const_anchor, NodePtr &reshard_node) const;
  Status HandleReshardNode(const OpDescPtr reshard_node_op, const std::vector<OutDataAnchorPtr> &src_anchors,
                           NodePtr &reshard_node) const;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_LOCAL_REDUCE_RESHARD_TASK_HANDLER_H_
