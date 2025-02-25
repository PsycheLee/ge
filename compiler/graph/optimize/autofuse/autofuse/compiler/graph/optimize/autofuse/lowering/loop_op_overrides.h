/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_OP_OVERRIDES_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_OP_OVERRIDES_H_

#include <memory>

#include "graph/anchor.h"
#include "graph/node.h"
#include "loop_common.h"

namespace ge {
namespace loop {
class OpOverrides {
 public:
  virtual ~OpOverrides() = default;

  virtual CseVar Load(const std::string &buffer, const TensorLoopDesc &loop_desc, const Expression &offset) = 0;
  virtual CseVar Load(const std::string &buffer, const TensorLoopDesc &loop_desc,
                      const TensorLoopDesc &loaded_loop_desc, const Expression &offset) = 0;
  virtual CseVar Store(const std::string &buffer, const CseVar &src, const TensorLoopDesc &loop_desc,
                       const Expression &offset) = 0;
  virtual CseVar StoreReduction(const std::string &buffer, const CseVar &src, ReduceType reduce_type,
                                const TensorLoopDesc &loop_desc, const Expression &offset) = 0;
  virtual CseVar StoreConcat(const std::string &buffer, const std::vector<CseVar> &inputs,
                             const TensorLoopDesc &loop_desc, const Expression &offset) = 0;
  virtual CseVar Scalar(const std::string &face, ge::DataType dtype) = 0;

  virtual CseVar Abs(const CseVar &x) = 0;
  virtual CseVar Exp(const CseVar &x) = 0;
  virtual CseVar Log(const CseVar &x) = 0;
  virtual CseVar IsNan(const CseVar &x) = 0;
  virtual CseVar Rsqrt(const CseVar &x) = 0;
  virtual CseVar Sigmoid(const CseVar &x) = 0;
  virtual CseVar Sign(const CseVar &x) = 0;
  virtual CseVar LogicalNot(const CseVar &x) = 0;
  virtual CseVar Neg(const CseVar &x) = 0;
  virtual CseVar Sqrt(const CseVar &x) = 0;

  virtual CseVar Add(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Sub(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Div(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Mul(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Where(const CseVar &x1, const CseVar &x2, const CseVar &x3) = 0;
  virtual CseVar LogicalAnd(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar LogicalOr(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar LessEqual(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar TrueDiv(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar EQ(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar NE(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar GT(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Maximum(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Minimum(const CseVar &x1, const CseVar &x2) = 0;
  virtual CseVar Relu(const CseVar &x) = 0;
  virtual CseVar Tanh(const CseVar &x) = 0;
  virtual CseVar Cast(const CseVar &x, ge::DataType dst_type) = 0;

  // 不同的后端可能实现不同的Cse能力，因此需要从OpOverrides中获取Cse后的Kernel输入与输出
  virtual std::vector<const ge::OutDataAnchor *> GetInputs() const = 0;
  virtual const ge::OutDataAnchor *GetOutput() const = 0;
  // 设置整个Loop的循序轴
  virtual void SetLoopAxis(const LoopAxis &loop_axis) = 0;
  // 每个Loop的输入和输出buffer均有唯一的名字，通过SetBufferSrc设置buffer对应的输入
  void SetBufferSrc(const std::string &name, const ge::OutDataAnchor *src) {
    buffer_src_[name] = src;
  }

 protected:
  const ge::OutDataAnchor *GetBufferSrc(const std::string &name) const {
    const auto iter = buffer_src_.find(name);
    if (iter == buffer_src_.end()) {
      return nullptr;
    }
    return iter->second;
  }

  ge::DataType GetBufferDtype(const std::string &name) const {
    const auto buffer = GetBufferSrc(name);
    if (buffer == nullptr || buffer->GetOwnerNode() == nullptr || buffer->GetOwnerNode()->GetOpDesc() == nullptr) {
      return ge::DT_UNDEFINED;
    }
    auto desc = buffer->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(buffer->GetIdx());
    if (desc == nullptr) {
      return ge::DT_UNDEFINED;
    }
    return desc->GetDataType();
  }

 private:
  std::map<std::string, const ge::OutDataAnchor *> buffer_src_;
};

using OpOverridesPtr = std::shared_ptr<OpOverrides>;

OpOverridesPtr Ops();

class OpsGuard {
 public:
  explicit OpsGuard(OpOverridesPtr overrides);

  ~OpsGuard();

 private:
  OpOverridesPtr prior_;
};
}  // namespace loop
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_OP_OVERRIDES_H_
