/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tprt_stub.h"

std::shared_ptr<ge::TprtStub> ge::TprtStub::instance_;

#ifdef __cplusplus
extern "C" {
#endif

tprt_node_handle_t tprt_graph_add_node_base(tprt_graph_t graph, tprt_function_header_t *func_header,
                                      const tprt_deps_t *pred_nodes, const tprt_task_attr_t *attr) {
  return ge::TprtStub::GetInstance()->tprt_graph_add_node_base(graph,func_header, pred_nodes, attr);
}

tprtErr_t tprt_graph_create(tprt_graph_t *graph) {
  return ge::TprtStub::GetInstance()->tprt_graph_create(graph);
}

tprtErr_t tprt_graph_destroy(tprt_graph_t graph) {
  return ge::TprtStub::GetInstance()->tprt_graph_destroy(graph);
}

tprtErr_t tprt_graph_node_add_pred(tprt_graph_t graph, tprt_node_handle_t node, const tprt_deps_t *pred_nodes) {
  return ge::TprtStub::GetInstance()->tprt_graph_node_add_pred(graph, node, pred_nodes);
}

tprtErr_t tprt_graph_node_add_succ(tprt_graph_t graph, tprt_node_handle_t node, const tprt_deps_t *succ_nodes) {
  return ge::TprtStub::GetInstance()->tprt_graph_node_add_succ(graph, node, succ_nodes);
}

tprtErr_t tprt_graph_exec_sync(tprt_graph_t graph) {
  return ge::TprtStub::GetInstance()->tprt_graph_exec_sync(graph);
}

tprtErr_t tprt_graph_exec_async(tprt_graph_t graph) {
  return ge::TprtStub::GetInstance()->tprt_graph_exec_async(graph);
}

tprtErr_t tprt_graph_wait(tprt_graph_t graph) {
  return ge::TprtStub::GetInstance()->tprt_graph_wait(graph);
}

tprtErr_t tprt_graph_set_task_branch_idx(tprt_task_result *task_result, const uint32_t branch_idx) {
  return ge::TprtStub::GetInstance()->tprt_graph_set_task_branch_idx(task_result, branch_idx);
}

tprtErr_t tprt_graph_set_task_error(tprt_task_result *task_result, const void *addr, const uint32_t size) {
  return ge::TprtStub::GetInstance()->tprt_graph_set_task_error(task_result, addr, size);
}

tprtErr_t tprt_graph_get_error_storage(void *graph, void **error_info) {
  return ge::TprtStub::GetInstance()->tprt_graph_get_error_storage(graph, error_info);
}

tprtErr_t tprt_graph_add_parallel_constraint(void *graph, const uint32_t parallel_num,
                                             tprt_parallel_constraint_t *constraint) {
  return ge::TprtStub::GetInstance()->tprt_graph_add_parallel_constraint(graph, parallel_num, constraint);
}

tprtErr_t tprt_graph_get_parallel_num(tprt_parallel_constraint_t constraint, uint32_t *parallel_num) {
  return ge::TprtStub::GetInstance()->tprt_graph_get_parallel_num(constraint, parallel_num);
}

void* tprt_alloc_auto_managed_control_task_function_storage() {
  return ge::TprtStub::GetInstance()->tprt_alloc_auto_managed_control_task_function_storage();
}

tprtErr_t tprt_init(const tprt_config_t cfg) {
  return ge::TprtStub::GetInstance()->tprt_init(cfg);
}

tprtErr_t tprt_task_attr_init(tprt_task_attr_t *attr) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_init(attr);
}

tprtErr_t tprt_task_attr_destroy(tprt_task_attr_t *attr) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_destroy(attr);
}

tprtErr_t tprt_task_attr_set_wait_any(tprt_task_attr_t *attr) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_set_wait_any(attr);
}

tprtErr_t tprt_task_attr_set_priority(tprt_task_attr_t *attr, uint8_t priority) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_set_priority(attr, priority);
}

tprtErr_t tprt_task_attr_set_parallel_constraint(tprt_task_attr_t *attr, tprt_parallel_constraint_t constraint) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_set_parallel_constraint(attr, constraint);
}

tprtErr_t tprt_task_attr_set_branch_node_num(tprt_task_attr_t *attr, uint32_t branch_node_num) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_set_branch_node_num(attr, branch_node_num);
}

tprtErr_t tprt_task_attr_set_name(tprt_task_attr_t *attr, const char *name) {
  return ge::TprtStub::GetInstance()->tprt_task_attr_set_name(attr, name);
}

tprtErr_t tprt_destroy() {
  return ge::TprtStub::GetInstance()->tprt_destroy();
}

tprtErr_t tprt_config_create(tprt_config_t *cfg) {
  return ge::TprtStub::GetInstance()->tprt_config_create(cfg);
}

tprtErr_t tprt_config_destroy(tprt_config_t cfg) {
  return ge::TprtStub::GetInstance()->tprt_config_destroy(cfg);
}

tprtErr_t tprt_config_set_cpu_worker_num(tprt_config_t cfg, const uint32_t cpu_worker_num) {
  return ge::TprtStub::GetInstance()->tprt_config_set_cpu_worker_num(cfg, cpu_worker_num);
}

tprtErr_t tprt_config_set_create_thread_on_activation(tprt_config_t cfg, const bool create_thread_on_activation) {
  return ge::TprtStub::GetInstance()->tprt_config_set_create_thread_on_activation(cfg, create_thread_on_activation);
}

tprtErr_t tprt_config_set_sleep_timeout(tprt_config_t cfg, const int64_t sleep_timeout) {
  return ge::TprtStub::GetInstance()->tprt_config_set_sleep_timeout(cfg, sleep_timeout);
}

tprtErr_t tprt_config_set_worker_init_callback_pro(tprt_config_t pimpl,
                                                   tprt_worker_init_cb_func_t worker_init_callback) {
  return ge::TprtStub::GetInstance()->tprt_config_set_worker_init_callback_pro(pimpl, worker_init_callback);
}

tprtErr_t tprt_config_set_sched_policy(tprt_config_t cfg, const uint32_t sched_policy) {
  return ge::TprtStub::GetInstance()->tprt_config_set_sched_policy(cfg, sched_policy);
}

tprtErr_t tprt_config_set_device_id(tprt_config_t cfg, const int32_t device_id) {
  return ge::TprtStub::GetInstance()->tprt_config_set_device_id(cfg, device_id);
}
#ifdef __cplusplus
}
#endif
