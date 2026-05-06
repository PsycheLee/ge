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
  uint64_t device_address;
  uint64_t size;
  uint64_t offset;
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
  std::map<uint64_t, uint64_t> cust_to_relevant_offset;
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

// ========================================================================
//                         弱符号 C 接口封装
// ========================================================================

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 设置模型 Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param model_info 模型 Dump 信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_set_model_info(void* handle,
                                                                     const ge::dump::ModelDumpInfo* model_info);

/**
 * @brief 添加 Task Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param task_info Task Dump 信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_add_task_info(void* handle,
                                                                   const ge::dump::TaskDumpInfo* task_info);

/**
 * @brief 下发 Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_dispatch_dump_info(void* handle);

/**
 * @brief 获取算子描述信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param task_id 任务 ID
 * @param stream_id 流 ID
 * @param op_info 输出的算子信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_get_op_desc_info(void* handle,
                                                                      uint32_t task_id,
                                                                      uint32_t stream_id,
                                                                      ge::OpDescInfo* op_info);

/**
 * @brief 清理资源（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 */
__attribute__((weak)) void ge_model_dump_manager_clear(void* handle);

#ifdef __cplusplus
}
#endif

#endif  // GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_MANAGER_H_
