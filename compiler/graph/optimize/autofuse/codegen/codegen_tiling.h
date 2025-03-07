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
                         const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const;
    std::string Generate(const ascir::HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                         const std::map<std::string, std::string> &shape_info) const;

   protected:
    std::string TilingFuncDef(const ascir::HintGraph &graph,
                              const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const;
    std::string TilingFuncDef(const ascir::HintGraph &graph,
                              const std::map<std::string, std::string> &shape_info) const;
    std::string InferShapeDef(const ascir::HintGraph &graph) const;
    std::string OpDef(const ascir::HintGraph &graph) const;

    std::string OpInputDef(const ascir::NodeView& node) const;
    std::string OpOutputDef(const ascir::NodeView& node) const;

    std::string ExternFunctionDeclare(const ascir::HintGraph &graph) const;

   private:
    std::string GenGetTilingSizeFunc(const ascir::HintGraph &graph,const std::string tiling) const;
    std::string GenTilingFunc(const ascir::HintGraph &graph, const std::string func, const std::string tiling) const;
    std::string GenExternTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info,
                                    const std::string func, const std::string tiling) const;
	std::string GenExternTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                                    const std::string func, const std::string tiling) const;
    TilingLibCodegenFunc codegen_func_{nullptr};
  };
}

#endif
