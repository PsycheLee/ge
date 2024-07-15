/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

// AUTO GEN PLEASE DO NOT MODIFY IT
#ifndef DOMI_OP_CONSTANT_OP_H_
#define DOMI_OP_CONSTANT_OP_H_
#include "parser/common/op_def/operator.h"
#include "framework/omg/parser/parser_types.h"

namespace ge {
class ConstantOperator : public ParserOperator {
 public:
  ConstantOperator();
  ~ConstantOperator() override;

  ConstantOperator &VectorAttr(std::string key, std::vector<int64_t> &value);

  ConstantOperator &DType(ge::DataType t);
  ge::DataType GetDType() const;
};
}  // namespace ge

#endif  // DOMI_OP_CONSTANT_OP_H_ AUTO GEN PLEASE DO NOT MODIFY IT
