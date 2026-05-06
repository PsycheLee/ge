/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_MANAGER_H_
#define GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_MANAGER_H_

#include <cstdint>
#include <map>
#include <memory>
#include "framework/common/ge_types.h"
#include "framework/common/ge_visibility.h"
#include "runtime/base.h"

namespace ge {
namespace dump {

// ============================================================
//                   前置声明
// ============================================================
class DataDumpImpl;
class ExceptionDumpImpl;
class OverflowDumpImpl;

// ============================================================
//                   数据结构体定义
// ============================================================

struct DumpTensorInfo {
  uint64_t args_offset;       // 这个 tensor 的地址在 args buffer 中的偏移（字节）
  uint64_t device_address;    // 暂时填 0，保留字段方便以后切模式
  uint64_t size;
  int32_t data_type;
  int32_t format;
  const int64_t* shape_dims;
  uint32_t shape_dims_num;
};

struct ModelDumpInfo {
  uint32_t model_id;
  const char* model_name;
  const char* root_graph_name;
  uint32_t device_id;
  rtModel_t rt_model_handle;
  uint64_t step_id_addr;
  uint64_t loop_cond_addr;
  uint64_t iterations_per_loop_addr;
};

struct TaskDumpInfo {
  const char* op_name;
  const char* op_type;
  uint32_t task_id;
  uint32_t stream_id;
  uint32_t context_id = 0;
  uint32_t thread_id = 0;
  uint64_t op_desc_id;
  uintptr_t args_base;
  size_t args_size;

  uint32_t input_num;
  const DumpTensorInfo* inputs;
  uint32_t output_num;
  const DumpTensorInfo* outputs;

  uint32_t workspace_num;
  const uint64_t* workspace_addrs;
  const uint64_t* workspace_sizes;

  uint32_t task_type;
  rtStream_t stream;
  bool is_raw_address = false;
};

// ============================================================
//                   ModelDumpManager 统一门面
// ============================================================

class VISIBILITY_EXPORT ModelDumpManager {
 public:
  // ========================================================================
  // 静态全局接口（进程初始化时调用）
  // ========================================================================
  static Status GlobalInit();

  // ========================================================================
  // 构造/析构（每个模型一个实例）
  // ========================================================================
  explicit ModelDumpManager(uint32_t model_id);
  ~ModelDumpManager();

  // 禁用拷贝
  ModelDumpManager(const ModelDumpManager&) = delete;
  ModelDumpManager& operator=(const ModelDumpManager&) = delete;

  // ========================================================================
  // 模型级信息接口
  // ========================================================================
  Status SetModelDumpInfo(const ModelDumpInfo& model_info);

  // ========================================================================
  // Task 级信息接口
  // ========================================================================
  Status AddTaskDumpInfo(const TaskDumpInfo& task_info);

  // ========================================================================
  // Dump 下发接口
  // ========================================================================
  Status DispatchDumpInfo();

  // ========================================================================
  // 异常查询接口
  // ========================================================================
  Status GetOpDescInfo(uint32_t task_id, uint32_t stream_id,
                        OpDescInfo& op_info) const;

  // ========================================================================
  // 生命周期管理
  // ========================================================================
  void Clear();

 private:
  uint32_t model_id_;
  ModelDumpInfo model_info_{};

  std::unique_ptr<DataDumpImpl> data_dump_impl_;
  std::unique_ptr<ExceptionDumpImpl> exception_impl_;
  std::unique_ptr<OverflowDumpImpl> overflow_impl_;
};

}  // namespace dump
}  // namespace ge

#endif  // GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_MANAGER_H_
