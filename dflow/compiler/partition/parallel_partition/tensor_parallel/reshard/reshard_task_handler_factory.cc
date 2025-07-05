/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler_factory.h"
#include "framework/common/types.h"
#include "common/checker.h"
#include "common/plugin/ge_util.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/cast_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/comm_group_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/concat_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/unique_concat_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/modify_value_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/send_recv_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/slice_by_axis_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/slice_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/split_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/transpose_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshape_reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/local_reduce_reshard_task_handler.h"

namespace ge {
namespace tp {
namespace {
template<typename T> ReshardTaskHandlerFactory::CreatorFunc GetCreatorFunc() {
  return [](const ReshardTaskContext &) {
    return MakeUnique<T>();
  };
}
}  // namespace

ReshardTaskHandlerFactory &ReshardTaskHandlerFactory::GetInstance() {
  static ReshardTaskHandlerFactory instance;
  return instance;
}

ReshardTaskHandlerFactory::ReshardTaskHandlerFactory() {
  Initialize();
}

void ReshardTaskHandlerFactory::Initialize() {
  SetCreatorFunc(kCommTaskTypeHcomAllGather, GetCreatorFunc<AllGatherReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeHcomAllReduce, GetCreatorFunc<AllReduceReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeHcomAllReduceMean, GetCreatorFunc<AllReduceMeanReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeHcomAllToAll, GetCreatorFunc<AllToAllReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeHcomReduceScatter, GetCreatorFunc<ReduceScatterReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeHcomBroadcast, GetCreatorFunc<BroadcastReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeConcat, GetCreatorFunc<ConcatReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeUniqueConcat, GetCreatorFunc<UniqueConcatReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeSlice, GetCreatorFunc<SliceReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeSliceByAxis, SliceByAxisReshardTaskHandler::Create);
  SetCreatorFunc(kCommTaskTypeSplit, GetCreatorFunc<SplitReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeTranspose, GetCreatorFunc<TransposeReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeSendReceive, GetCreatorFunc<SendRecvReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeModifyValue, GetCreatorFunc<ModifyValueReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeLocalReduce, GetCreatorFunc<LocalReduceReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeReshape, GetCreatorFunc<ReshapeReshardTaskHandler>());
  SetCreatorFunc(kCommTaskTypeCast, GetCreatorFunc<CastReshardTaskHandler>());
}

std::unique_ptr<ReshardTaskHandler> ReshardTaskHandlerFactory::Create(const std::string &task_type,
                                                                      ReshardTaskContext *context) {
  GE_ASSERT_NOTNULL(context);
  const auto &creator_func = creator_func_by_type_[task_type];
  GE_ASSERT_NOTNULL(creator_func, "No creator for task type = [%s]", task_type.c_str());
  auto handler = creator_func(*context);
  GE_ASSERT_NOTNULL(handler);
  handler->SetContext(context);
  return handler;
}

void ReshardTaskHandlerFactory::SetCreatorFunc(const std::string &task_type,
                                               const ReshardTaskHandlerFactory::CreatorFunc &func) {
  creator_func_by_type_.emplace(task_type, func);
}
}  // namespace tp
}  // namespace ge
