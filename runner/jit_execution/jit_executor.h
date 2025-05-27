/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef JIT_EXECUTOR_H
#define JIT_EXECUTOR_H
#include <vector>
#include <queue>
#include <mutex>

#include "runtime/base.h"
#include "exe_graph/runtime/tensor.h"
#include "external/ge/ge_api_types.h"

#include "exe_points/execution_order.h"
#include "compile_context.h"
#include "runner/session/inner_session.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/type_utils.h"

namespace ge {
struct UserGraphExecution {
  UserGraphExecution(uint32_t user_graph_id, std::vector<Tensor> inputs, RunAsyncCallback callback)
      : user_graph_id(user_graph_id), external_inputs(std::move(inputs)), callback(std::move(callback)) {
    rt_inputs.resize(external_inputs.size());
    inputs_memblocks.resize(external_inputs.size());
  }
  ~UserGraphExecution() = default;
  uint32_t user_graph_id;
  std::vector<Tensor> external_inputs;
  std::vector<gert::Tensor> rt_inputs;
  std::vector<MemBlock *> inputs_memblocks;
  RunAsyncCallback callback;

  std::string ToString() {
    std::stringstream ss;
    ss << "ExeTask inputs_size: [" << rt_inputs.size() << "],";
    for (size_t i = 0U; i < external_inputs.size(); ++i) {
      auto ge_tensor = TensorAdapter::AsGeTensor(external_inputs[i]);
      ss << i << ":[";
      ss << "shape:[" << ge_tensor.GetTensorDesc().GetShape().ToString() << "],";
      ss << "origin_shape:[" << ge_tensor.GetTensorDesc().GetOriginShape().ToString() << "],";
      ss << "format:[" << TypeUtils::FormatToSerialString(ge_tensor.GetTensorDesc().GetFormat()) << "],";
      ss << "origin_format:[" << TypeUtils::FormatToSerialString(ge_tensor.GetTensorDesc().GetOriginFormat()) << "],";
      ss << "dtype:[" << TypeUtils::DataTypeToSerialString(ge_tensor.GetTensorDesc().GetDataType()) << "]";
      ss << "]";
    }
    return ss.str();
  }
};
using UserGraphExecutionQueue = std::queue<std::unique_ptr<UserGraphExecution>>;

class JitExecutor {
 public:
  static std::unique_ptr<JitExecutor> Create(InnerSession &inner_session, UserGraphExecutionQueue &task_queue,
                                             ExecutionOrder &order, CompileContext &compile_context, std::mutex &mutex);

  Status Run(UserGraphExecution &&task);

  Status Finalize();

  bool IsUserGraphNeedRebuild();
 private:
  JitExecutor(InnerSession &inner_session, UserGraphExecutionQueue &task_queue, ExecutionOrder &order,
              CompileContext &compile_context, std::mutex &mutex);
  Status CompileAndLoad(const std::vector<gert::Tensor> &inputs, GuardedExecutionPoint *gep, uint32_t &instance_id,
                        rtStream_t stream);

 private:
  InnerSession &inner_session_;
  UserGraphExecutionQueue &task_queue_;
  ExecutionOrder &order_;
  CompileContext &compile_context_;
  std::mutex &mutex_;
  std::map<const GuardedExecutionPoint *, uint32_t> geps_to_inner_ge_graph_id_;
  rtStream_t stream_{nullptr};
  std::shared_ptr<ge::Allocator> device_allocator_;
  int32_t device_id_{-1};
  std::vector<uint32_t> compiled_ge_graph_id_;
};
}  // namespace ge

#endif  // JIT_EXECUTOR_H
