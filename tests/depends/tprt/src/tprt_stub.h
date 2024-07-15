/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __INC_LLT_TPRT_STUB_H
#define __INC_LLT_TPRT_STUB_H

#include "tprt/src/api/cpp/graph.hpp"
#include "tprt/src/api/c/graph.h"
#include "tprt/src/api/c/task.h"
#include "tprt/src/api/c/config.h"

namespace ge {
class TprtStub {
 public:
  virtual ~TprtStub() = default;

  static TprtStub *GetInstance() {
    if (instance_ == nullptr) {
      instance_ = std::make_shared<TprtStub>();
    }
    return instance_.get();
  }

  static void SetInstance(const std::shared_ptr<TprtStub> &instance) {
    instance_ = instance;
  }

  static void Reset() {
    instance_.reset();
  }

  virtual tprt_node_handle_t tprt_graph_add_node_base(tprt_graph_t graph, tprt_function_header_t *func_header,
                                                      const tprt_deps_t *pred_nodes, const tprt_task_attr_t *attr) {
    return reinterpret_cast<tprt_node_handle_t>(0x123456);
  }

  virtual tprtErr_t tprt_graph_create(tprt_graph_t *graph) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_destroy(tprt_graph_t graph) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_node_add_pred(tprt_graph_t graph, tprt_node_handle_t node,
                                             const tprt_deps_t *pred_nodes) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_node_add_succ(tprt_graph_t graph, tprt_node_handle_t node,
                                             const tprt_deps_t *succ_nodes) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_exec_sync(tprt_graph_t graph) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_exec_async(tprt_graph_t graph) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_wait(tprt_graph_t graph) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_set_task_branch_idx(tprt_task_result *task_result, const uint32_t branch_idx) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_set_task_error(tprt_task_result *task_result, const void *addr, const uint32_t size) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_get_error_storage(void *graph, void **error_info) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_add_parallel_constraint(void *graph, const uint32_t parallel_num,
                                                       tprt_parallel_constraint_t *constraint) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_graph_get_parallel_num(tprt_parallel_constraint_t constraint, uint32_t *parallel_num) {
    return TPRT_ERROR_NONE;
  }

  virtual void *tprt_alloc_auto_managed_control_task_function_storage() {
    return nullptr;
  }

  virtual tprtErr_t tprt_init(const tprt_config_t cfg) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_init(tprt_task_attr_t *attr) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_destroy(tprt_task_attr_t *attr) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_set_wait_any(tprt_task_attr_t *attr) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_set_priority(tprt_task_attr_t *attr, uint8_t priority) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_set_parallel_constraint(tprt_task_attr_t *attr,
                                                           tprt_parallel_constraint_t constraint) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_set_branch_node_num(tprt_task_attr_t *attr, uint32_t branch_node_num) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_task_attr_set_name(tprt_task_attr_t *attr, const char *name) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_destroy() {
    return TPRT_ERROR_NONE;
  }
  virtual tprtErr_t tprt_config_create(tprt_config_t *cfg) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_destroy(tprt_config_t cfg) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_cpu_worker_num(tprt_config_t cfg, const uint32_t cpu_worker_num) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_create_thread_on_activation(tprt_config_t cfg,
                                                                const bool create_thread_on_activation) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_sleep_timeout(tprt_config_t cfg, const int64_t sleep_timeout) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_worker_init_callback_pro(tprt_config_t pimpl,
                                                             tprt_worker_init_cb_func_t worker_init_callback) {
    worker_init_callback(0);
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_sched_policy(tprt_config_t cfg, const uint32_t sched_policy) {
    return TPRT_ERROR_NONE;
  }

  virtual tprtErr_t tprt_config_set_device_id(tprt_config_t cfg, const int32_t device_id) {
    return TPRT_ERROR_NONE;
  }

 private:
  static std::shared_ptr<TprtStub> instance_;
};
}  // namespace ge
#endif  // __INC_LLT_TPRT_STUB_H
