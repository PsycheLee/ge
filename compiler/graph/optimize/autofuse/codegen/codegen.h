/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __AUTOFUSE_CODEGEN_H__
#define __AUTOFUSE_CODEGEN_H__

#include "ascir.h"
#include "codegen_tiling.h"
#include "ascgen_log.h"
#include "schedule_result.h"

namespace codegen {
struct CodegenResult {
  std::string proto;
  std::string tiling_data;
  std::string tiling;
  std::string kernel;
  std::string infer_shape;
};

struct CodegenOptions {
  std::string tiling_lib_path;
  std::string tiling_lib_codegen_symbol;
};

class Codegen {
 public:
  explicit Codegen(const CodegenOptions& options);
  Status Generate(const ascir::HintGraph &graph,
                         const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const;
  Status Generate(const ascir::HintGraph &graph,
                         const std::map<std::string, std::string> &shape_info,
                         const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const;

  std::string GenerateProto(const ascir::HintGraph& graph) const;
  std::string GenerateTilingData(const ascir::HintGraph& graph,
                                 const std::vector<ascir::ScheduleResult>& schedule_results) const;
  std::string GenerateTiling(const ascir::HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                             const std::map<std::string, std::string> &shape_info) const;
  Status GenerateKernel(const ascir::HintGraph &graph,
                             const std::vector<ascir::ScheduleResult>& schedule_results, std::string &result) const;
  std::string GenGetKernelAndJson(const std::string& kernel_path, const std::string& json_path) const;
  std::string GenerateInferShape(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                 const std::map<std::string, std::string> &shape_info) const;

 private:
  TilingLib tiling_lib_;
};
} // namespace codegen

#endif

