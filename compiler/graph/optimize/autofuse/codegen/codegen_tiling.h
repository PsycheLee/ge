#ifndef __CODEGEN_TILING_H__
#define __CODEGEN_TILING_H__
#include <sstream>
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
    std::string TilingFuncDef(const ascir::HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results, 
                              const std::map<std::string, std::string> &shape_info) const;
    std::string InferShapeDef(const ascir::HintGraph &graph) const;
    std::string OpDef(const ascir::HintGraph &graph) const;

    std::string OpInputDef(const ascir::NodeView& node) const;
    std::string OpOutputDef(const ascir::NodeView& node) const;

    std::string ExternFunctionDeclare(const ascir::HintGraph &graph) const;

   private:
    std::string GenGetTilingSizeFunc(const ascir::HintGraph &graph,const std::string tiling) const;
    std::string GenTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                              const std::vector<ascir::ScheduleResult>& schedule_results, const std::string func,
                              const std::string tiling) const;
	  std::string GenExternTilingFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                                    const std::string func, const std::string tiling) const;
    void TilingSetShapeDim(std::stringstream& tiling_set_shape_dim,const std::string& var_define, 
                           const std::vector<ascir::ScheduleResult>& schedule_results) const;
    std::string GenTilingCacheFunc(const ascir::HintGraph &graph, const std::map<std::string, std::string> &shape_info) const;
    std::string TilingGenWorkspaceSize(const std::vector<ascir::ScheduleResult>& schedule_results) const;
    void TilingMappingSymbolToTiling(const std::vector<ascir::ScheduleResult>& schedule_results,
                                     std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const;
    void TilingProcessSymbolToTiling(const ascir::ImplGraph &graph, size_t res_num, size_t group_num,
                                     std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const;
    TilingLibCodegenFunc codegen_func_{nullptr};
  };
}

#endif
