/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_SINKABLE_OP_EXECUTION_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_SINKABLE_OP_EXECUTION_CONTEXT_H_

#include <type_traits>
#include <memory>
#include "tensor.h"
#include "exe_graph/runtime/extended_kernel_context.h"

namespace gert {
using rtStream = void *;
enum class SinkableOpIo : uint32_t {
  kInput = 0,
  kOutput,
};
class SinkableOpExecutionContext : public ExtendedKernelContext {
 public:
  /**
   * 获取所属的执行流
   * @return
   */
  rtStream GetStream() const;

  /**
   * 根据输入index，获取输入shape指针
   * @param index 输入index
   * @return 输入shape指针，index非法时，返回空指针
   */
  const Shape *GetInputShape(const size_t index) const {
    if (index >= GetComputeNodeInputNum()) {
      return nullptr;
    }
    return GetInputPointer<Shape>(index);
  }
  /**
   * 根据输入index，获取输出tensor指针
   * 若算子被配置为'data'数据依赖，则返回的Tensor对象中保存了Host内存地址；反之，内存地址为nullptr。
   * @param index 输入index
   * @return 输入tensor指针，index非法时，返回空指针
   */
  const Tensor *GetInputTensor(const size_t index) const {
    if (index >= GetComputeNodeInputNum()) {
      return nullptr;
    }
    return GetInputPointer<Tensor>(index);
  }

  /**
   * 基于算子IR原型定义，获取`OPTIONAL_INPUT`类型的输入tensor指针
   * 若算子被配置为'data'数据依赖，则返回的Tensor对象中保存了Host内存地址；反之，内存地址为nullptr。
   * @param ir_index IR原型定义中的index
   * @return tensor指针，index非法，或该INPUT没有实例化时，返回空指针
   */
  const Tensor *GetOptionalInputTensor(const size_t ir_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, 0);
  }

  /**
   * 基于算子IR原型定义，获取`OPTIONAL_INPUT`类型的输入shape指针
   * @param ir_index IR原型定义中的index
   * @return shape指针，index非法，或该INPUT没有实例化时，返回空指针
   */
  const Shape *GetOptionalInputShape(const size_t ir_index) const {
    return GetDynamicInputPointer<Shape>(ir_index, 0);
  }

  /**
   * 基于算子IR原型定义，获取`DYNAMIC_INPUT`类型的输入shape指针
   * @param ir_index IR原型定义中的index
   * @param relative_index 该输入实例化后的相对index，例如某个DYNAMIC_INPUT实例化了3个输入，那么relative_index的有效范围是[0,2]
   * @return shape指针，index或relative_index非法时，返回空指针
   */
  const Shape *GetDynamicInputShape(const size_t ir_index, const size_t relative_index) const {
    return GetDynamicInputPointer<Shape>(ir_index, relative_index);
  }

  /**
   * 基于算子IR原型定义，获取`DYNAMIC_INPUT`类型的输入tensor指针
   * 若算子被配置为'data'数据依赖，则返回的Tensor对象中保存了Host内存地址；反之，内存地址为nullptr。
   * @param ir_index IR原型定义中的index
   * @param relative_index 该输入实例化后的相对index，例如某个DYNAMIC_INPUT实例化了3个输入，那么relative_index的有效范围是[0,2]
   * @return tensor指针，index或relative_index非法时，返回空指针
   */
  const Tensor *GetDynamicInputTensor(const size_t ir_index, const size_t relative_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, relative_index);
  }

  /**
   * 基于算子IR原型定义，获取`REQUIRED_INPUT`类型的输入Tensor指针
   * 若算子被配置为'data'数据依赖，则返回的Tensor对象中保存了Host内存地址；反之，内存地址为nullptr。
   * @param ir_index IR原型定义中的index
   * @return Tensor指针，index非法时，返回空指针
   */
  const Tensor *GetRequiredInputTensor(const size_t ir_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, 0);
  }
  /**
   * 基于算子IR原型定义，获取`REQUIRED_INPUT`类型的输入shape指针，shape中包含了原始shape与运行时shape
   * @param ir_index IR原型定义中的index
   * @return shape指针，index非法，或该INPUT没有实例化时，返回空指针
   */
  const Shape *GetRequiredInputShape(const size_t ir_index) const {
    return GetDynamicInputPointer<Shape>(ir_index, 0);
  }

  /**
   * 根据输出index，获取输出shape指针
   * @param index 输出index
   * @return 输出shape指针，index非法时，返回空指针
   */
  const Shape *GetOutputShape(const size_t index) {
    const size_t output_num = GetComputeNodeOutputNum();
    if (index >= output_num) {
      return nullptr;
    }
    const size_t input_num = GetComputeNodeInputNum();
    return GetInputPointer<Shape>(input_num + index);
  }

  /**
   * 获取index指定的输出Tensor指针
   * @param index 输出索引
   * @return 输出Tensor指针，异常时返回空指针
   */
  const Tensor *GetOutputTensor(size_t index) const {
    const size_t output_num = GetComputeNodeOutputNum();
    if (index >= output_num) {
      return nullptr;
    }
    const size_t input_num = GetComputeNodeInputNum();
    return GetInputPointer<Tensor>(input_num + index);
  }

  /**
   * 分配workspace内存，placement为device
   * @param size 内存大小，单位为字节
   * @return 地址指针，异常时返回空指针
   * 生命周期：内存由context构造方管理，接口调用者不需要主动释放
   */
  void *MallocWorkSpace(size_t size);

  void *RegisterBin(const void *data, size_t size) {
    // todo
    (void)data;
    (void)size;
    return nullptr;
  }

  ge::graphStatus SpecifyIoOffset(SinkableOpIo type, size_t offset[], size_t offset_num);
  void *HostArgsToDevice(const void* host_args, size_t arg_size);

  ge::graphStatus SetBlockDim(uint32_t block_dim);
  uint32_t GetBlockDim() const;

  /**
   * 注册kernel bin地址与大小
   * 注意：context不持有该内存，调用方需保证data在context使用期间有效
   */
  ge::graphStatus SetKernelBin(std::shared_ptr<const void> data, uint32_t size);
  const uint8_t *GetKernelBinAddr() const;
  uint32_t GetKernelBinSize() const;
  std::vector<uint64_t> GetIoAddrs() const;

  ge::graphStatus SetCustomKernelName(std::string custom_kernel_name);
  std::string GetCustomKernelName();

  ge::graphStatus SetStubFuncName(std::string stub_func_name);
  std::string GetStubFuncName();

 private:
  enum class AdditionalInputIndex : uint32_t {
    kDeviceAllocator = 0,
    kStream,
    // add new extend output here
    kNum
  };

  enum class AdditionalOutputIndex : uint32_t {
    kWorkSpace, // can be delete
    KKernelArgs,
    // add new extend output here
    kNum
  };
};

static_assert(std::is_standard_layout<SinkableOpExecutionContext>::value,
              "The class SinkableOpExecutionContext must be a POD");
}  // namespace gert
#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_SINKABLE_OP_EXECUTION_CONTEXT_H_
