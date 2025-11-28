/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_API_C_WRAPPER_UTILS_H
#define GE_API_C_WRAPPER_UTILS_H
#include <cstdlib>
#include <cstring>
#include <vector>
#include "graph/gnode.h"
#include "graph/ascend_string.h"
#include "graph/utils/math_util.h"
#include "common/checker.h"

namespace ge {
namespace c_wrapper {

// 通用释放函数
template <typename T>
void SafeFree(T *p) {
  if (p != nullptr) {
    std::free(p);
  }
}

// 为 POD 向量分配一块新内存并拷贝
template <typename T>
T *MallocCopy(const std::vector<T> &v) {
  if (v.empty()) {
    return nullptr;
  }
  T *buf = static_cast<T *>(std::malloc(sizeof(T) * v.size()));
  if (buf == nullptr) {
    return nullptr;
  }
  if (ge::GeMemcpy(ge::PtrToPtr<T, uint8_t>(buf), sizeof(T) * v.size(), ge::PtrToPtr<T, const uint8_t>(v.data()),
                   sizeof(T) * v.size()) != ge::SUCCESS) {
    SafeFree(buf);
    return nullptr;
  }
  return buf;
}

// 安全的字符串拷贝函数，使用malloc分配内存
inline char *MallocCopyString(const char *src) {
  if (src == nullptr) {
    return nullptr;
  }
  size_t len = std::strlen(src);
  std::vector<char> v(src, src + len + 1);  // +1 for null terminator
  return MallocCopy(v);
}

// 返回一块连续内存，FreeListString一次释放
inline char **MallocCopyListString(const std::vector<ge::AscendString> &v, int64_t *size) {
  if (v.empty()) {
    *size = 0;
    return nullptr;
  }
  *size = static_cast<int64_t>(v.size());

  // 计算总内存需求：指针数组 + 所有字符串数据
  size_t ptr_bytes = sizeof(char *) * v.size();
  size_t total_data_len = 0;
  for (const auto &s : v) {
    total_data_len += s.GetLength() + 1U;
  }
  size_t total = ptr_bytes + total_data_len;

  char **base = static_cast<char **>(std::malloc(total));
  if (base == nullptr) {
    return nullptr;
  }
  char *data_area = reinterpret_cast<char *>(base) + ptr_bytes;
  char *cursor = data_area;
  for (size_t i = 0; i < static_cast<size_t>(*size); ++i) {
    const std::string s = v[i].GetString();
    const size_t len = s.size() + 1U;
    if (ge::GeMemcpy(ge::PtrToPtr<char, uint8_t>(cursor), len, ge::PtrToPtr<const char, const uint8_t>(s.c_str()),
                     len) != ge::SUCCESS) {
      SafeFree(base);
      return nullptr;
    }
    base[i] = cursor;
    cursor += len;
  }
  return base;
}

inline GNode **VecGNodesToArray(std::vector<GNodePtr> nodes, size_t *node_num) {
  GE_ASSERT_NOTNULL(node_num);
  *node_num = nodes.size();
  auto c_nodes = new (std::nothrow) GNode *[*node_num];
  GE_ASSERT_NOTNULL(c_nodes);
  for (size_t i = 0U; i < *node_num; ++i) {
    c_nodes[i] = new (std::nothrow) GNode(*nodes.at(i));
    GE_ASSERT_NOTNULL(c_nodes[i]);
  }
  return c_nodes;
}

inline Tensor **VecTensorToArray(std::vector<Tensor> tensors, size_t *tensor_num) {
  GE_ASSERT_NOTNULL(tensor_num);
  *tensor_num = tensors.size();
  auto c_tensors = new (std::nothrow) Tensor *[*tensor_num];
  GE_ASSERT_NOTNULL(c_tensors);
  for (size_t i = 0U; i < *tensor_num; ++i) {
    c_tensors[i] = new (std::nothrow) Tensor(tensors.at(i));
    GE_ASSERT_NOTNULL(c_tensors[i]);
  }
  return c_tensors;
}

inline GNode **VecGNodesToArray(std::vector<GNode> nodes, size_t *node_num) {
  GE_ASSERT_NOTNULL(node_num);
  *node_num = nodes.size();
  auto c_nodes = new (std::nothrow) GNode *[*node_num];
  GE_ASSERT_NOTNULL(c_nodes);
  for (size_t i = 0U; i < *node_num; ++i) {
    c_nodes[i] = new (std::nothrow) GNode(nodes.at(i));
    GE_ASSERT_NOTNULL(c_nodes[i]);
  }
  return c_nodes;
}

inline int64_t *VecDimsToArray(std::vector<int64_t> dims, size_t *dims_num) {
  GE_ASSERT_NOTNULL(dims_num);
  *dims_num = dims.size();
  auto c_dims = new (std::nothrow) int64_t[*dims_num];
  GE_ASSERT_NOTNULL(c_dims);
  for (size_t i = 0U; i < *dims_num; ++i) {
    c_dims[i] = dims.at(i);
  }
  return c_dims;
}

inline const char *AscendStringToChar(const AscendString &s) {
  return MallocCopyString(s.GetString());
}
}  // namespace c_wrapper
}  // namespace ge
#endif  // GE_API_C_WRAPPER_UTILS_H
