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
#include "base/model_info.h"
#include "base/base_types.h"
#include "gen_model_info/parser/tuning_space.h"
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
   std::vector<Expr> input_strides;  // tensor的input_strides
 };

class NodeDetail {
 public:
  std::string name;
  std::string optype;
  std::string input_dtype; 
  std::string output_dtype; 
  std::vector<Expr> input_dims;
  std::vector<Expr> output_dims;
  NodeDetail() = default;
  NodeDetail(const std::string &node_name, const std::string &op_type, const std::string &input_data_type,
              const std::string &output_data_type) : name(node_name), optype(op_type), input_dtype(input_data_type), output_dtype(output_data_type) {}
 };

 struct NodePerfInfo {
  std::string optype;
  std::string input_dtype; 
  std::string output_dtype; 
  std::vector<Expr> dims;
  NodePerfInfo(const std::string &op_type, const std::string &input_data_type, const std::string &output_data_type,
          const std::vector<Expr> &node_dims) : optype(op_type), input_dtype(input_data_type), output_dtype(output_data_type) {
    for (const auto &dim : node_dims) {
      dims.emplace_back(dim);
    }
  }
 };

 struct PerfOutputInfo {
  std::map<PipeType, Expr> pipe_res;
  std::map<Expr, TenaryOp, ExprCmp> tenary_ops;
  std::string ToString() {
    std::string res;
    auto replace_vars = ConcursiveReplaceVars(tenary_ops);
    for (const auto &pair : pipe_res) {
      res += PipeType2Str.at(pair.first) + ":" + Str(pair.second.Replace(replace_vars)) + ",";
    }
    return res;
  }
 };

 using Perf = ge::Status (*)(const std::vector<TensorShapeInfo> &input_shapes,
  const std::vector<TensorShapeInfo> &output_shapes,
  const ge::AscNodePtr &node,
  PerfOutputInfo &res);

 using Func = ge::Status (*)(const std::map<std::string, float> &param_map,
  const std::vector<Expr> &dims, Expr &res);

 ge::Status GetPerf(const std::string &optype, const std::string &input, const std::string &output, const std::vector<Expr> &dims, Expr &res);
 ge::Status SetNodeDetail(const std::vector<TensorShapeInfo> &input_shapes, const std::vector<TensorShapeInfo> &output_shapes, NodeDetail &node_info);
 ge::Status SetDims(const std::vector<Expr> &dims, NodeDetail &node_info);
 ge::Status SetDims(const std::vector<Expr> &input_dims, const std::vector<Expr> &output_dims, NodeDetail &node_info);
 NodeDetail GenNodeDetail(const std::string &input_dtype, const std::string &output_dtype, const std::vector<Expr> dims);
 Expr GetPipeCost(const PerfOutputInfo &perf_res, const PipeType &pipe_type);
}
#endif  // ATT_UTIL_TOOL_FUNC_H_
 