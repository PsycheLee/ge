/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_CUSTOM_OPS_STUB_H
#define GE_CUSTOM_OPS_STUB_H
#include <cstddef>
#include <vector>

#include "graph/custom_op.h"

using namespace ge;
class MyCustomOp : public BaseCustomOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  };
};

class MySerializableCustomOp : public SerializableCustomOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  };

  graphStatus Serialize(std::vector<uint8_t> &out) override {
    out = {1U, 2U, 3U};
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const uint8_t *data, size_t len) override {
    (void)data;
    (void)len;
    return GRAPH_SUCCESS;
  }
};

class MySerializableCustomOpFailed : public SerializableCustomOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  };

  graphStatus Deserialize(const uint8_t *data, size_t len) override {
    (void)data;
    (void)len;
    return GRAPH_FAILED;
  }
};

REG_AUTO_MAPPING_OP(MyCustomOp);
REG_AUTO_MAPPING_OP(MySerializableCustomOp);
#endif