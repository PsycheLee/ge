/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_VEC_FUNC_CALL_H__
#define __AUTOFUSE_VEC_FUNC_CALL_H__

#include "vf_loop.h"
#include "../codegen_kernel.h"
#include "vf_loop.h"
#include "common_utils.h"
namespace codegen {
class VfCall : public ApiCall {
 public:
  explicit VfCall(const std::string &api_name = "VfCall") : ApiCall(api_name), root_loop_(ge::kIdNone) {}
  ~VfCall() final;

  // todo::当前不支持通过node获取owner asc graph, 暂时先通一个set方法保存
  void SetOwerAscGraph(ge::AscGraph &asc_graph) {
    owner_asc_graph_ = asc_graph;
  }

  // 生成vf func的定义
  Status GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const;
  Status GenerateFuncDefinition(const Tiler &tiler, std::stringstream &ss) const;

  // 生成vf func的调用
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  std::string &result) const override;

  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;

  Status ParseAttr(const ascir::NodeView &node) override;
  Status ParseSubGraph(const ascir::NodeView &node, const ascir::ImplGraph &graph);

 private:
  std::string vf_call_name_;
  TensorManager tensor_mgr_;
  VFLoop root_loop_;
  std::string max_dtype_size_;
  ge::AscGraph owner_asc_graph_;
};
}  // namespace codegen
#endif  // __AUTOFUSE_VEC_FUNC_CALL_H__