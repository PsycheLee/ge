/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef ATT_UTIL_TOOL_FUNC_H_
#define ATT_UTIL_TOOL_FUNC_H_

#include <nlohmann/json.hpp>
#include <fstream>
#include "base/base_types.h"
#include "gen_model_info/api_perf_register/params/params_default.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"

using Json = nlohmann::json;
namespace att {
 struct TensorShapeInfo {
   inline std::string GetDimExpr() const
   {
     std::stringstream ss;
     for (size_t i = 0U; i < dims.size(); i++) {
       if (i == (dims.size() - 1U)) {
         ss << dims[i];
       } else {
         ss << dims[i] << ",";
       }
     }
     return ss.str();
   }
 #ifndef FORMULAS_PERF
   inline std::string GetHashKey() const
   {
     std::stringstream ss;
     ss << "D" << data_type_size << "P" << static_cast<uint32_t>(loc) << "L" << dims.size();
     return ss.str();
   }
 #endif
   uint32_t data_type_size;
   std::string data_type;
   HardwareDef loc;
   std::vector<Expr> dims;
   std::vector<Expr> repeats;  // tensor的repeat
   std::vector<Expr> strides;  // tensor的stride
 };

 using Perf = ge::Status (*)(const std::vector<TensorShapeInfo> &input_shapes,
  const std::vector<TensorShapeInfo> &output_shapes,
  const ge::AscNodePtr &node,
  std::map<PipeType, Expr> &res);

 using Func = ge::Status (*)(const std::map<std::string, float> &param_map,
  const std::vector<Expr> &dims, Expr &res);

 ge::Status GetPerf(const std::string &optype, const std::string &input, const std::string &output, const std::vector<Expr> &dims, Expr &res);
 ge::Status UtilSinPerf(const std::string &input_dtype, const std::string &output_dtype,
    const std::vector<Expr> &data_size, const Perf &op, std::map<PipeType, Expr> &res);
 ge::Status UtilBiPerf(const std::string &input_dtype, const std::string &output_dtype,
    const std::vector<Expr> &data_size, const Perf &op, std::map<PipeType, Expr> &res);
 Expr GetPipeCost(const std::map<PipeType, Expr> &pipe_cost, const PipeType &pipe_type);
}
#endif  // ATT_UTIL_TOOL_FUNC_H_
 