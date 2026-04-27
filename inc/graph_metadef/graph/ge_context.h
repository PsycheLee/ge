/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_GRAPH_GE_CONTEXT_H_
#define INC_GRAPH_GE_CONTEXT_H_

#include <string>
#include <map>
#include <vector>
#include "graph/ge_error_codes.h"
#include "graph/option/optimization_option.h"
#include "exe_graph/runtime/sinkable_op_execution_context.h"

namespace ge {
class GEContext {
 public:
  graphStatus GetOption(const std::string &key, std::string &option);
  const std::string &GetReadableName(const std::string &key);
  bool GetHostExecFlag() const;
  bool GetTrainGraphFlag() const;
  bool IsOverflowDetectionOpen() const;
  bool IsGraphLevelSat() const;
  uint64_t GetInputFusionSize() const;
  uint64_t SessionId() const;
  uint32_t DeviceId() const;
  int32_t StreamSyncTimeout() const;
  int32_t EventSyncTimeout() const;
  void Init();
  void SetSessionId(const uint64_t session_id);
  void SetContextId(const uint64_t context_id);
  void SetCtxDeviceId(const uint32_t device_id);
  void SetStreamSyncTimeout(const int32_t timeout);
  void SetEventSyncTimeout(const int32_t timeout);
  graphStatus SetOptionNameMap(const std::string &option_name_map_json);
  void SetMultiBatchShapeIndex(uint32_t graph_id,
      const std::map<int32_t, std::vector<int32_t>> &data_index_and_shape_map);
  const std::map<int32_t, std::vector<int32_t>> GetMultiBatchShapeIndex(uint32_t graph_id);
  OptimizationOption &GetOo() const;

 private:
  thread_local static uint64_t session_id_;
  thread_local static uint64_t context_id_;
  uint32_t device_id_ = 0U;
  // GEContext不允许拓展新的成员变量
};  // class GEContext

/// Get context
/// @return
GEContext &GetContext();
static_assert(sizeof(GEContext) == 4U, "Do not add member to a thread-safe global variable");

class VirtualMemoryBlockManager {
 public:
  VirtualMemoryBlockManager() {}
  VirtualMemoryBlockManager(const VirtualMemoryBlockManager &) = delete;
  VirtualMemoryBlockManager(VirtualMemoryBlockManager &&) = delete;
  VirtualMemoryBlockManager &operator=(const VirtualMemoryBlockManager &) = delete;
  VirtualMemoryBlockManager &operator=(VirtualMemoryBlockManager &&) = delete;
  virtual void *Malloc(const std::string &purpose, const size_t size) = 0;
  virtual void CopyH2d(void *dev_addr, size_t dev_size, const void *host_addr, size_t host_size) = 0;
  virtual void Release() = 0;
  virtual ~VirtualMemoryBlockManager() = default;
};

class SinkableOpKernelArgs {
 public:
  void* HostArgsToDevice(ge::VirtualMemoryBlockManager *allocator, const void* host_args, size_t arg_size);
  Status SpecifyIoOffset(gert::SinkableOpIo type, size_t offset[], size_t offset_num);

  std::map<size_t, std::vector<size_t>> input_offsets_map;
  std::map<size_t, std::vector<size_t>> output_offsets_map;
  void *dev_addr{nullptr};
  std::vector<uint64_t> io_addrs;
  size_t len{0U};
  uint32_t block_dim{0U};
  void *workspace_addr{nullptr};
  std::shared_ptr<const uint8_t[]> kernel_bin_addr;
  uint32_t kernel_bin_size{0U};
  std::string custom_kernel_name;
  std::string stub_func_name;
};
}  // namespace ge
#endif  //  INC_GRAPH_GE_CONTEXT_H_
