/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_MODIFY_VALUE_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_MODIFY_VALUE_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"

namespace ge {
namespace tp {
class ModifyValueReshardTaskHandler : public ReshardTaskHandler {
 public:
  Status HandleReshardTask() override;

 private:
  Status CreateConstantNode(const ModifyValueReshardTask &task_info, const DataType data_type, NodePtr &node_ptr) const;
  Status CreateReshardNode(const ModifyValueReshardTask &task_info, const GeTensorDesc &tensor_desc,
                           const Node &constant_node, NodePtr &modify_value_node) const;
  static Status SetTensorValue(const DataType data_type, const ModifyValueReshardTask &task_info, GeTensor &ge_tensor);
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_MODIFY_VALUE_RESHARD_TASK_HANDLER_H_
