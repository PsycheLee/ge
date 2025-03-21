/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "codegen_proto.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"

using namespace ascir;
using namespace codegen;
using namespace ge::ops;

OpParamDesc::OpParamDesc(const std::string &name, const std::string &param_type, const std::vector<ge::DataType> &type,
                         const std::vector<ge::Format> &format)
    : name(name), param_type(param_type), type(type), format(format) {}

OpProto OpProto::FromGraph(const ascir::HintGraph &graph) {
  OpProto proto;
  proto.op  = graph.GetName();
  proto.language = "cpp";

  for (auto input : graph.GetInputNodes()) {
    if (!IsOps<ge::ascir_op::Data>(input)) {
      throw std::runtime_error("Graph input should be Data");
    }

    proto.input_desc.emplace_back(OpParamDesc(input->GetName(), "required", {input->outputs[0].attr.dtype}, {ge::FORMAT_ND}));
  }

  for (auto output : graph.GetAllNodes()) {
    if (IsOps<ge::ascir_op::Output>(output)) {
    }
  }
  return proto;
}

void codegen::to_json(nlohmann::json &j, const OpParamDesc &param) {
  j = nlohmann::json{{"name", param.name}, {"param_type", param.param_type}};

  static const std::string dtypes[] = {
    [ge::DT_FLOAT] = "fp32" ,
    [ge::DT_FLOAT16] = "fp16" ,
    [ge::DT_INT8] = "int8" ,
    [ge::DT_INT32] = "int32" ,
    [ge::DT_UINT8] = "uint8" ,
    "",
    [ge::DT_INT16] = "int16" ,
    [ge::DT_UINT16] = "uint16" ,
    [ge::DT_UINT32] = "uint32" ,
    [ge::DT_INT64] = "int64" ,
    [ge::DT_UINT64] = "uint64" ,
    [ge::DT_DOUBLE] = "" ,
    [ge::DT_BOOL] = "uint8" ,
    [ge::DT_STRING] = "" ,
    [ge::DT_DUAL_SUB_INT8] = "" ,
    [ge::DT_DUAL_SUB_UINT8] = "" ,
    [ge::DT_COMPLEX64] = "" ,
    [ge::DT_COMPLEX128] = "" ,
    [ge::DT_QINT8] = "" ,
    [ge::DT_QINT16] = "" ,
    [ge::DT_QINT32] = "" ,
    [ge::DT_QUINT8] = "" ,
    [ge::DT_QUINT16] = "" ,
    [ge::DT_RESOURCE] = "" ,
    [ge::DT_STRING_REF] = "" ,
    [ge::DT_DUAL] = "" ,
    [ge::DT_VARIANT] = "" ,
    [ge::DT_BF16] = "" ,
    [ge::DT_UNDEFINED] = "" ,
    [ge::DT_INT4] = "" ,
    [ge::DT_UINT1] = "" ,
    [ge::DT_INT2] = "" ,
    [ge::DT_UINT2] = "" ,
    [ge::DT_COMPLEX32] = "" ,
  };
  for (auto dtype : param.type) {
    if (dtype > sizeof(dtypes) / sizeof(std::string)) {
        throw std::runtime_error("Unsupported dtype");
    }

    j["type"].push_back(dtypes[dtype]);
  }

  const std::string formats[] = {[ge::FORMAT_NCHW] = "NCHW", [ge::FORMAT_NHWC] = "NHWC", [ge::FORMAT_ND] = "ND"};
  for (auto format : param.format) {
    if (format > sizeof(formats) / sizeof(std::string)) {
        throw std::runtime_error("Unsupported format");
    }

    j["format"].push_back(formats[format]);
  }
}

void codegen::to_json(nlohmann::json &j, const OpProto &proto) {
  j = nlohmann::json{{"op", proto.op},
           {"language", proto.language},
           {"input_desc", proto.input_desc},
           {"output_desc", proto.output_desc}};
}
