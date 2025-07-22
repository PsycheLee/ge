/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef __AUTOFUSE_MICRO_API_CALL_H__
#define __AUTOFUSE_MICRO_API_CALL_H__

#include <string>
#include "ascir.h"
namespace codegen {

class MicroApiTensor {
 public:
  virtual ~MicroApiTensor() = default;
  explicit MicroApiTensor(uint32_t id) name_("v_reg_" + std::to_string(id)), id_(id){}

 private:
  std::string name_;
  uint32_t id_;
};

class MicroApiCall {
 public:
  explicit MicroApiCall(const std::string &api_name, const std::string &mask_reg)
      : api_name_(api_name), mask_reg_(mask_reg) {}
  ~MicroApiCall() final = default;

  // 生成micro api的调用
  Status Generate() const {
    // todo:待实现
    return ge::SUCCESS;
  }

  // 添加输入tensor
  Status AddInputTensor(const MicroApiTensor *tensor) {
    // todo:待实现
    return ge::SUCCESS;
  }
  // 添加输出tensor
  Status AddOutputTensor(MicroApiTensor &tensor) {
    // todo:待实现
    return ge::SUCCESS;
  }
 private:

 private:
  std::string api_name_;
  std::string mask_reg_;
  std::vector<const MicroApiTensor *> inputs;
  std::vector<MicroApiTensor> outputs;
  // todo::
};
}  // namespace codegen
#endif // __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__