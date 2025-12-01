/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_TENSOR_LIKE_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_TENSOR_LIKE_H_

#include <memory>
#include <vector>
#include "es_tensor_holder.h"

namespace ge {
namespace es {

/**
 * @brief 类 Tensor 类型，支持 EsTensorHolder、标量和向量
 *
 * 该类用于统一处理 Tensor 输入和标量/向量输入，支持：
 * - EsTensorHolder
 * - int64_t、float
 * - std::vector<int64_t>、std::vector<float>
 */
class EsTensorLike {
 public:
  /**
   * @brief 构造函数，使用张量持有者、标量和多维向量初始化
   * @param tensor 张量持有者、标量和多维向量
   */
  EsTensorLike(const EsTensorHolder &tensor);
  EsTensorLike(const nullptr_t);
  EsTensorLike(const int64_t value);
  EsTensorLike(const float value);
  EsTensorLike(const std::vector<int64_t> &values);
  EsTensorLike(const std::vector<float> &values);

  /**
   * @brief 析构函数
   */
  ~EsTensorLike();

  EsTensorLike(const EsTensorLike &) = delete;
  EsTensorLike(EsTensorLike &&) = delete;
  EsTensorLike &operator=(const EsTensorLike &) = delete;
  EsTensorLike &operator=(EsTensorLike &&) = delete;

  /**
   * @brief 获取当前 TensorLike 对应 Tensor 的 owner builder。
   *
   * @return EsCGraphBuilder指针
   */
  EsCGraphBuilder *GetOwnerBuilder() const;

  /**
   * @brief 将当前 EsTensorLike 转换为 EsTensorHolder
   *
   * - 若本身是 Tensor，则直接返回内部 TensorHolder；
   * - 若是标量/向量，则创建对应的常量 Tensor。
   *
   * @param graph 所属的图构建器
   * @return 转换后的EsTensorHolder
   */
  EsTensorHolder ToTensorHolder(EsCGraphBuilder *graph) const;

 private:
  class EsTensorLikeImpl;
  std::unique_ptr<EsTensorLikeImpl> impl_;
};

/**
 * @brief 从EsTensorLike对象中获取owner builder
 * @param tensor_like EsTensorLike对象
 * @return C层builder指针
 */
inline EsCGraphBuilder *ResolveBuilderImpl(const EsTensorLike &tensor_like) {
  return tensor_like.GetOwnerBuilder();
}

/**
 * @brief 从EsTensorHolder向量中获取owner builder
 * @param tensors EsTensorHolder向量
 * @return C层builder指针
 */
inline EsCGraphBuilder *ResolveBuilderImpl(const std::vector<EsTensorHolder> &tensors) {
  for (const auto &tensor : tensors) {
    EsCGraphBuilder *builder = ResolveBuilderImpl(tensor);
    if (builder != nullptr) {
      return builder;
    }
  }
  return nullptr;
}

/**
 * @brief 无参数时返回nullptr
 */
inline EsCGraphBuilder *ResolveBuilder() {
  return nullptr;
}

/**
 * @brief 从Tensor对象/向量中获取owner builder
 * @param first Tensor对象/向量
 * @param rest 剩余的Tensor对象/向量
 * @return C层builder指针
 */
template <typename T, typename... Ts>
inline EsCGraphBuilder *ResolveBuilder(const T& first, const Ts&... rest) {
  EsCGraphBuilder *builder = ResolveBuilderImpl(first);
  if (builder != nullptr) {
    return builder;
  }
  return ResolveBuilder(rest...);
}
}  // namespace es
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_TENSOR_LIKE_H_
