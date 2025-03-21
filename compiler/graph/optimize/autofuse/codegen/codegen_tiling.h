/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __CODEGEN_TILING_H__
#define __CODEGEN_TILING_H__

#include "ascir.h"
#include "schedule_result.h"

namespace codegen {
  using TilingLibCodegenFunc = bool (*)(const std::string &op_name,
                                        const std::vector<ascir::ScheduleResult>& schedule_results,
                                        std::map<std::string, std::string> &options,
                                        std::string &tiling_func);

  class TilingLib {
   public:
    TilingLib(const std::string &lib_path, const std::string &codegen_symbol_name);
    std::string Generate(const ascir::HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                         const std::map<std::string, std::string> &shape_info) const;

   protected:
    std::string TilingFuncDef(const ascir::HintGraph &graph,
                              const std::map<std::string, std::string> &shape_info) const;
    std::string InferShapeDef(const ascir::HintGraph &graph) const;
    std::string OpDef(const ascir::HintGraph &graph) const;

    std::string OpInputDef(const ascir::NodeView& node) const;
    std::string OpOutputDef(const ascir::NodeView& node) const;

    std::string ExternFunctionDeclare(const ascir::HintGraph &graph) const;

   private:
    std::string GenGetTilingSizeFunc(const ascir::HintGraph &graph,const std::string tiling) const;
    std::string GenTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                              const std::string func, const std::string tiling) const;
	  std::string GenExternTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                                    const std::string func, const std::string tiling) const;
    TilingLibCodegenFunc codegen_func_{nullptr};
  };
}

#endif
