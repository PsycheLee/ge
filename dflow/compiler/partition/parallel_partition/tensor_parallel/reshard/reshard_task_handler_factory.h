/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"
#include <memory>
#include <map>

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_TASK_HANDLER_FACTORY_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_TASK_HANDLER_FACTORY_H_

namespace ge {
namespace tp {
class ReshardTaskHandlerFactory {
 public:
  using CreatorFunc = std::function<std::unique_ptr<ReshardTaskHandler>(const ReshardTaskContext &)>;
  static ReshardTaskHandlerFactory &GetInstance();
  ReshardTaskHandlerFactory();
  ~ReshardTaskHandlerFactory() = default;

  std::unique_ptr<ReshardTaskHandler> Create(const std::string &task_type, ReshardTaskContext *context);

 private:
  void Initialize();
  void SetCreatorFunc(const std::string &task_type, const CreatorFunc &func);
  std::map<std::string, CreatorFunc> creator_func_by_type_;
};
}  // namespace tp
}  // namespace ge
#endif // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_TASK_HANDLER_FACTORY_H_
