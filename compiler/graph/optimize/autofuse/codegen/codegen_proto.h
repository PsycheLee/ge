/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __CODEGEN_PROTO_H__
#define __CODEGEN_PROTO_H__

#include "nlohmann/json.hpp"
#include "graph/types.h"
#include "ascir.h"

namespace codegen {
class OpParamDesc {
 public:
  std::string name;
  std::string param_type;
  std::vector<ge::DataType> type;
  std::vector<ge::Format> format;

  OpParamDesc(const std::string &name, const std::string &param_type, const std::vector<ge::DataType> &type,
              const std::vector<ge::Format> &format);
};

class OpProto {
 public:
  std::string op;
  std::string language;
  std::vector<OpParamDesc> input_desc;
  std::vector<OpParamDesc> output_desc;

  static OpProto FromGraph(const ascir::HintGraph& graph);
};

void to_json(nlohmann::json& j, const OpParamDesc& p);
void to_json(nlohmann::json& j, const OpProto& p);
};

#endif
