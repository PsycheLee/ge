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
    std::string Generate(const std::vector<ascir::ScheduleResult>& schedule_results,
                         const std::map<std::string, std::string> &shape_info) const;
    std::string GenerateForInductor(const std::vector<ascir::ScheduleResult>& schedule_results) const;

   protected:
    std::string TilingFuncDef(const std::vector<ascir::ScheduleResult>& schedule_results, 
                              const std::map<std::string, std::string> &shape_info) const;
    std::string TilingFuncDefForInductor(const std::vector<ascir::ScheduleResult>& schedule_results) const;
    std::string GetTilingHeaders(const std::vector<ascir::ScheduleResult>& schedule_results) const;
    std::string InferShapeDef(const ascir::HintGraph &graph) const;
    std::string OpDef(const ascir::HintGraph &graph) const;

    std::string OpInputDef(const ascir::NodeView& node) const;
    std::string OpOutputDef(const ascir::NodeView& node) const;

    std::string ExternFunctionDeclare(const std::vector<ascir::ScheduleResult>& schedule_results,
                                      const std::string tiling) const;
   private:
    std::string GenGetTilingSizeFunc(const std::string graph_name, const std::string tiling) const;
    std::string GenTilingFunc(const std::map<std::string, std::string> &shape_info,
                              const std::vector<ascir::ScheduleResult>& schedule_results, const std::string func,
                              const std::string tiling) const;
    std::string GenTilingFuncForInductor(const std::vector<ascir::ScheduleResult>& schedule_results,
                                         const std::string func, const std::string tiling) const;
    std::string GenPgoTilingFunc(const std::vector<ascir::ScheduleResult>& schedule_results,
                                 const std::string& func, const std::string& tiling,
                                 std::stringstream& shape_dim_def,
                                 std::stringstream& tiling_set_shape_dim) const;    
    std::string GenPgoAutofuseTiling(std::stringstream& shape_dim_def, std::stringstream& tiling_set_shape_dim,
                                         const std::string& tiling) const;
    std::string GenPgoTilingSearch(std::stringstream& shape_dim_def, std::stringstream& tiling_set_shape_dim,
                                         const std::string& tiling) const;
    std::string GenSavePGOSearchTilingDataFunc(const std::vector<ascir::ScheduleResult> &schedule_results,
                                         const std::string func, const std::string tiling) const;
    void GenSavePGOSingleGroup(const ascir::ScheduleGroup& schedule_group, std::stringstream& ss) const;
    void GenSavePGOProcessMultiGroup(uint64_t pos, const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                     std::stringstream &ss) const;
    std::string GenExternTilingFunc(const std::vector<ascir::ScheduleResult>& schedule_results,
                                    const std::map<std::string, std::string> &shape_info,
                                    const std::string func, const std::string tiling) const;
    void TilingSetShapeDim(std::stringstream& tiling_set_shape_dim,const std::string& var_define, 
                           const std::vector<ascir::ScheduleResult>& schedule_results) const;
    std::string GenTilingCacheFunc(const std::vector<ascir::ScheduleResult>& schedule_results,
                                   const std::map<std::string, std::string> &shape_info) const;
    std::string TilingGenWorkspaceSize(const std::vector<ascir::ScheduleResult>& schedule_results) const;
    void TilingMappingSymbolToTiling(const std::vector<ascir::ScheduleResult>& schedule_results,
                                     std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const;
    void TilingProcessSymbolToTiling(const ascir::ImplGraph &graph, size_t res_num, size_t group_num,
                                     std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const;
    std::string GenCheckStaticShapeFunc() const;
    TilingLibCodegenFunc codegen_func_{nullptr};
  };
}

#endif
