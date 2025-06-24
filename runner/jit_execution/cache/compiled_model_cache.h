/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef COMPILEDMODELCACHE_H
#define COMPILEDMODELCACHE_H
#include <vector>
#include <mutex>

#include "runner/jit_execution/exe_points/execution_order.h"
#include "runner/jit_execution/compile_context.h"
#include "runner/session/inner_session.h"

namespace ge {

struct SliceGraphInfo {
  int64_t slice_graph_id;
  uint32_t max_cnt;
};

struct SlicingResult {
  std::string user_graph_key;
  uint32_t user_graph_id;
  std::vector<SliceGraphInfo> slice_graph_infos;
};

struct GuardedExecutionPointInfo {
  std::string gep_graph_key;
};

struct GuardedExecutionPointInfoList {
  std::vector<GuardedExecutionPointInfo> gep_list;
};

/**
 * 该类管理一张UserGraph中的编译缓存结果和断图结果
 * 包括 ExecutionOrder(EO)/ExecutionPoint(EP)/GuardExecutionPoint(GEP)
 */
class CompiledModelCache {
 public:
  CompiledModelCache() = delete;

  CompiledModelCache(uint32_t user_graph_id, CompileContext &context, InnerSession &inner_session);

  CompiledModelCache(const CompiledModelCache &) = delete;

  CompiledModelCache &operator=(const CompiledModelCache &) = delete;

  ~CompiledModelCache() = default;

  Status AddGuardedExecutionPointGraphKey(const GuardedExecutionPoint *gep);

  Status EmplaceGuardedExecutionPointOption(const GuardedExecutionPoint *gep,
                                            std::map<std::string, std::string> &options);

  Status GetGuardedExecutionPointGraphKey(const GuardedExecutionPoint *gep, std::string &gep_graph_key);

  /* create or emplace gep_graph_key for option */
  Status CreateKeyOptionForGep(const GuardedExecutionPoint *gep, std::map<std::string, std::string> &options);

  /* 编译缓存加载相关函数 */
  Status RestoreCache(ExecutionOrder &order);

  // Save all cache.
  Status SaveCache(const ExecutionOrder &order);

  /* check whether the gep has been registered in cmc */
  Status HasGuardedExecutionPointRegistered(const GuardedExecutionPoint *gep, bool &has_registered);

  /* delete the directory of the current user_graph */
  Status ClearCache() const;

 private:
  uint32_t user_graph_id_;

  CompileContext &compile_context_; // todo: currently no use yet

  InnerSession &inner_session_; // todo: currently no use yet

  std::string user_graph_key_;

  std::string root_dir_;  // cache_dir when jit is opened

  // gep pointer to gep_graph_key
  std::map<const GuardedExecutionPoint *, std::string> gep_to_gep_graph_key_;

  // used to save the eps that have newly added geps.
  std::set<const ExecutionPoint*> updated_eps;

  std::mutex cmc_mutex_;

  Status RestoreExecutionPoint(const std::string &root_dir, const SliceGraphInfo &slice_graph_info,
                               std::unique_ptr<ExecutionPoint> &exec_point_ptr);

  Status RestoreGuardedExecutionPoint(const GuardedExecutionPointInfo &info, ExecutionPoint &exec_point);

  /* 编译缓存落盘相关函数 */
  Status SaveExecutionPoint(const ExecutionPoint &exec_point);

  Status SaveGuardExecutionPoint(const ExecutionPoint &exec_point,
                                  const std::vector<std::unique_ptr<GuardedExecutionPoint>> &geps);
};
}  // namespace ge

#endif  // COMPILEDMODELCACHE_H
