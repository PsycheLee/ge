/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gert {
/**
 * Host Args 更新上下文。
 * 用于在自定义算子执行前，根据运行时信息更新 Host 侧参数。
 * 采用 Pimpl 设计，通过 void* 句柄隐藏实现细节，保证 ABI 稳定性。
 */
class UpdateHostArgsContext {
 public:
  /**
   * 构造函数，指定输入、输出和 workspace 的数量
   * @param input_count 输入数量
   * @param output_count 输出数量
   * @param workspace_count workspace 数量
   */
  UpdateHostArgsContext(size_t input_count, size_t output_count, size_t workspace_count);

  UpdateHostArgsContext() = default;
  ~UpdateHostArgsContext();

  UpdateHostArgsContext(UpdateHostArgsContext &&other) noexcept;
  UpdateHostArgsContext &operator=(UpdateHostArgsContext &&other) noexcept;

  UpdateHostArgsContext(const UpdateHostArgsContext &) = delete;
  UpdateHostArgsContext &operator=(const UpdateHostArgsContext &) = delete;

  /**
   * 获取指定 index 的输入 Tensor 设备地址
   * @param index 输入索引
   * @return 设备地址指针，越界返回 nullptr
   */
  void *GetInputTensorAddr(size_t index) const;

  /**
   * 获取指定 index 的输出 Tensor 设备地址
   * @param index 输出索引
   * @return 设备地址指针，越界返回 nullptr
   */
  void *GetOutputTensorAddr(size_t index) const;

  /**
   * 获取指定 index 的 workspace 设备地址
   * @param index workspace 索引
   * @return 设备地址指针，越界返回 nullptr
   */
  void *GetWorkspaceAddr(size_t index) const;

  /**
   * 获取 Host 参数缓冲区地址
   * @return 缓冲区指针，未设置时返回 nullptr
   */
  void *GetHostArgsBuffer() const;

  /**
   * 获取 Host 参数缓冲区大小
   * @return 缓冲区大小（字节），未设置时返回 0
   */
  size_t GetHostArgsSize() const;

  /**
   * 获取输入数量
   * @return 输入数量
   */
  size_t GetInputCount() const;

  /**
   * 获取输出数量
   * @return 输出数量
   */
  size_t GetOutputCount() const;

  /**
   * 获取 workspace 数量
   * @return workspace 数量
   */
  size_t GetWorkspaceCount() const;

  /**
   * 获取上下文版本号
   * @return 版本号
   */
  uint32_t GetVersion() const;

  void UpdateActiveAddrs(const std::vector<void *> &input_addrs,
                         const std::vector<void *> &output_addrs,
                         const std::vector<void *> &workspace_addrs);

  void SetHostArgsBuffer(void *buf, size_t size);

 private:
  void *impl_ = nullptr;
};
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
