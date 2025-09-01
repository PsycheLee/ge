#include "codegen_tiling.h"
#include "codegen_tiling_data.h"

#include <string>
#include <cstdlib>

#include "dlfcn.h"

#include "ascir_ops.h"
#include "ascir_ops_utils.h"

#include "codegen_tiling_data.h"
#include "common_utils.h"
#include "gen_tiling_impl.h"
#include "common/ge_common/debug/log.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace codegen {
using namespace ge::ascir_op;
using namespace ascir;
using namespace codegen;
using namespace ge::ops;
using namespace ascgen_utils;

TilingLib::TilingLib(const std::string &lib_path, const std::string &codegen_symbol_name) {
  GELOGI("TilingLib lib_path:%s, symbol_name:%s", lib_path.c_str(), codegen_symbol_name.c_str());
  if (lib_path.empty() || codegen_symbol_name.empty()) {
    GELOGI("TilingLib using default att api: GenTilingImplAutoFuseV3");
    this->codegen_func_ = att::GenTilingImplAutoFuseV3;
    return;
  }

  this->codegen_func_ = nullptr;
  std::string real_lib_path;
  if (!ascgen_utils::GetRealPath(lib_path, real_lib_path)) {
    GELOGE(ge::FAILED, "lib_path::%s realpath failed", lib_path.c_str());
    return;
  }
  auto handle = dlopen(real_lib_path.c_str(), RTLD_LAZY);
  GE_CHK_BOOL_EXEC(handle != nullptr, return, "TilingLib lib dlopen fail lib_path:%s", real_lib_path.c_str());

  auto func = dlsym(handle, codegen_symbol_name.c_str());
  if (func == nullptr) {
    GELOGE(ge::FAILED, "TilingLib function dlsym fail symbol_name:%s", codegen_symbol_name.c_str());
    dlclose(handle);
    return;
  }

  this->codegen_func_ = reinterpret_cast<TilingLibCodegenFunc>(func);
}

std::map<std::string, std::string> TilingLib::GenerateForInductor(
    const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::map<std::string, std::string> tiling_file_name_to_content = GetTilingHeaders(fused_schedule_result, true);
  for (const auto &[key, value] : tiling_file_name_to_content) {
    GE_CHK_BOOL_RET_STATUS_NOLOG(key != INVALID_TILING, tiling_file_name_to_content);
  }
  std::stringstream ss;
  ss << kTilingHeadInclude << std::endl;
  ss << kTilingHeadCceKtTestGuard << std::endl;
  ss << kTilingHeadTilingContext << std::endl;
  ss << kTilingHeadEndGuard << std::endl;
  ss << TilingFuncDefForInductor(fused_schedule_result) << std::endl;
  // 生成GenConstTilingData方法
  ss << TilingData("Autofuse").GenerateConst(fused_schedule_result) << std::endl;
  tiling_file_name_to_content[kTilingDefAndConstIdentify] += ss.str();

  return tiling_file_name_to_content;
}

std::map<std::string, std::string> TilingLib::Generate(const ascir::FusedScheduledResult &fused_schedule_result,
                                                       const std::map<std::string, std::string> &shape_info,
                                                       const std::string &core_num) const {
  std::map<std::string, std::string> tiling_file_name_to_content = GetTilingHeaders(fused_schedule_result, false);
  for (const auto &[key, value] : tiling_file_name_to_content) {
    GE_CHK_BOOL_RET_STATUS_NOLOG(key != INVALID_TILING, tiling_file_name_to_content);
  }
  std::stringstream ss;
  ss << kTilingHeadInclude << std::endl;
  ss << kTilingHeadCceKtTestGuard << std::endl;
  ss << kTilingHeadTilingContext << std::endl;
  ss << kTilingHeadEndGuard << std::endl;
  ss << TilingFuncDef(fused_schedule_result, shape_info, core_num) << std::endl;
  // 生成GenConstTilingData方法
  ss << TilingData("Autofuse").GenerateConst(fused_schedule_result, false) << std::endl;
  tiling_file_name_to_content[kTilingDefAndConstIdentify] += ss.str();

  return tiling_file_name_to_content;
}

std::string TilingLib::PGOHeadersWithoutCodegenFunc() const {
  std::stringstream ss;
	ss << "#include <iostream>" << std::endl;
	ss << "#include <fstream>" << std::endl;
	ss << "#include <cinttypes>" << std::endl;
	ss << "#include <sys/syscall.h>" << std::endl;
	ss << "#include <unistd.h>" << std::endl;
	ss << "#include \"toolchain/slog.h\"" << std::endl;
	ss << "#define OP_LOGD(name, fmt, ...)" << std::endl;
	ss << "#define OP_LOGI(name, fmt, ...)" << std::endl;
	ss << "#define GE_MODULE_NAME static_cast<int32_t>(45)" << std::endl;
	ss << "inline uint64_t GetTid() {" << std::endl;
	ss << "     return static_cast<uint64_t>(syscall(__NR_gettid));" << std::endl;
	ss << "}" << std::endl;

	ss << "#define GELOGE(ERROR_CODE, fmt, ...)" << std::endl;

	ss << "#define OP_LOGE(name, fmt, ...)" << std::endl;
	ss << "#define OP_NAME \"asc0000_autofused_abs\"" << std::endl;
  ss << "#define Max(a, b) ((double)(a) > (double)(b) ? (a) : (b))" << std::endl;
  ss << "#define Min(a, b) ((double)(a) < (double)(b) ? (a) : (b))" << std::endl;
  ss << "#define Log(a) (log((double)(a)))" << std::endl;
  ss << "#define Pow(a, b) pow(a, b)" << std::endl;
  ss << "#define Rational(a, b) ((double)(a) / (double)(b))" << std::endl;
  ss << "" << std::endl;

  return ss.str();
}

std::string TilingLib::GetTilingIncludeHead(void) const {
  std::stringstream ss;
  ss << "#ifndef __AUTOFUSE_TILING_FUNC_COMMON_H__" << std::endl;
  ss << "#define __AUTOFUSE_TILING_FUNC_COMMON_H__" << std::endl;
  ss << "#include <stdexcept>" << std::endl;
  ss << "#include <sstream>" << std::endl;
  ss << "#include <cmath>" << std::endl;
  ss << "#include \"autofuse_tiling_data.h\"" << std::endl;
  ss << kTilingHeadCceKtTestGuard << std::endl;
  ss << "#include \"exe_graph/runtime/infer_shape_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/kernel_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/continuous_vector.h\"" << std::endl;
  ss << "#include \"platform/platform_infos_def.h\"" << std::endl;
  ss << "#include \"platform_ascendc.h\"" << std::endl;

  return ss.str();
}

std::map<std::string, std::string> TilingLib::GetTilingHeaders(const ascir::FusedScheduledResult &fused_schedule_result,
                                        bool is_inductor_scene) const {
  std::stringstream ss;
  std::string graph_name = GenValidName(fused_schedule_result.fused_graph_name.GetString());
  ss << GetTilingIncludeHead();
  ss << "#endif" << std::endl;
  ss << std::endl;

  std::map<std::string, std::string> tiling_file_name_to_content;
  std::string tiling_name = "AutofuseTilingData";
  ss << PGOProfilingCallbackDef(fused_schedule_result, tiling_name);
  if (this->codegen_func_ != nullptr && !IsEmptyTensorSence(fused_schedule_result)) {
    std::map<std::string, std::string> options;
    tiling_file_name_to_content[kTilingHeadIdentify] += ss.str();
    options.emplace("tiling_data_type_name", tiling_name);
    options.emplace("solver_type", "AxesReorder");
    GE_CHK_BOOL_EXEC(this->codegen_func_(fused_schedule_result.fused_graph_name.GetString(), fused_schedule_result,
                                         options, tiling_file_name_to_content, is_inductor_scene),
                     return tiling_file_name_to_content, "Codegen Gen tiling func failed, graph:%s",
                     graph_name.c_str());
  } else {
    ss << PGOHeadersWithoutCodegenFunc();
    GELOGI("TilingLib generate stub GetTiling func start");
    ss << "namespace optiling {" << std::endl;
    ss << "extern \"C\" bool GetTiling(AutofuseTilingData& tiling_data, int32_t tilingCaseId=-1) {" << std::endl;
    ss << "  return true;" << std::endl;
    ss << "}" << std::endl;
    ss << "inline bool IsEqual(double a, double b) {return true;}" << std::endl;
    ss << "bool PGOSearchTilingKey(std::vector<AutofuseTilingDataPerf>& tiling_data_list, "
       << "AutofuseTilingData &tiling_data, int32_t tilingCaseId, AutofuseTilingData* autofuseTilingData, ";
    ss << PGOSearchFuncInputOutputCallBackDef(fused_schedule_result);
    ss << "void* stream, uint32_t workspaceSize, double& out_best_perf"
       << ") {return true;} " << std::endl;
	  ss << "bool PGOByCoreNumSearchTilingKey(std::vector<AutofuseTilingData>& tiling_data_list, "
	     << "AutofuseTilingData* tiling_data, uint32_t max_block_dim=48)"
       << " {return true;}" << std::endl;
    ss << "}" << std::endl;
    ss << std::endl;
    tiling_file_name_to_content[kTilingHeadIdentify] += ss.str();
  }
  std::stringstream ss_end;
  ss_end << "#endif // __AUTOFUSE_TILING_FUNC_COMMON_H__" << std::endl;
  tiling_file_name_to_content[kTilingHeadIdentify] += ss_end.str();

  return tiling_file_name_to_content;
}

std::string TilingLib::TilingFuncDefForInductor(const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  std::string graph_name = ascgen_utils::GenValidName(fused_schedule_result.fused_graph_name.GetString());
  std::string tiling_func_name = "AutofuseTiling";
  std::string tiling_data_name = "AutofuseTilingData";

  ss << this->GenGetTilingSizeFunc(graph_name, tiling_data_name) << std::endl;
  ss << this->GenGetWorkspaceSizeFunc(tiling_data_name, fused_schedule_result) << std::endl;
  ss << this->GenTilingFuncForInductor(fused_schedule_result, tiling_func_name, tiling_data_name) << std::endl;
  ss << kTilingHeadCceKtTestGuard << std::endl;
  ss << this->ExternFunctionDeclare(fused_schedule_result, tiling_data_name) << std::endl;
  ss << "#endif" << std::endl;

  return ss.str();
}

std::string TilingLib::TilingFuncDef(const ascir::FusedScheduledResult &fused_schedule_result,
                                     const std::map<std::string, std::string> &shape_info,
                                     const std::string &core_num) const {
  std::stringstream ss;
  std::string graph_name = ascgen_utils::GenValidName(fused_schedule_result.fused_graph_name.GetString());
  std::string tiling_func_name = "AutofuseTiling";
  std::string tiling_data_name = "AutofuseTilingData";

  ss << this->GenGetTilingSizeFunc(graph_name, tiling_data_name) << std::endl;
  ss << this->GenGetWorkspaceSizeFunc(tiling_data_name, fused_schedule_result) << std::endl;
  ss << this->GenTilingFunc(shape_info, fused_schedule_result, tiling_func_name, tiling_data_name) << std::endl;
  ss << kTilingHeadCceKtTestGuard << std::endl;
  ss << this->GenExternTilingFunc(fused_schedule_result, shape_info, tiling_func_name, tiling_data_name, core_num) << std::endl;
  ss << this->GenTilingCacheFunc(fused_schedule_result, shape_info);
  // 生成判断是否为静态shape的接口
  bool is_static = IsStaticSchedResult(fused_schedule_result);
  ss << GenCheckStaticShapeFunc(is_static);
  ss << this->GenDfxInputSymbolInfo(fused_schedule_result, shape_info);
  ss << "#endif" << std::endl;

  return ss.str();
}

void TilingLib::TilingProcessSymbolToTiling(const ascir::ImplGraph &graph, size_t graph_num, size_t res_num,
                                            size_t group_num,
                                            std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const {
  for (auto size : graph.GetAllSizeVar()) {
    if (size->expr.IsConstExpr()) {
      continue;
    }
    std::string ori_sym = ge::SymbolicUtils::ToString(size->expr);
    std::string tiling_var = "t.graph" + std::to_string(graph_num) + "_result" + std::to_string(res_num) + "_g" +
                             std::to_string(group_num) + "_tiling_data";
    ori_sym_tiling_map[ori_sym] = tiling_var;
    GELOGD("TilingProcessSymbolToTiling make tiling var set [%s:%s]", ori_sym.c_str(), tiling_var.c_str());
  }
}

void TilingLib::TilingMappingSymbolToTiling(const ascir::FusedScheduledResult &fused_schedule_result,
                                            std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const {
  for (size_t i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); i++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[i];
    if ((scheduled_results.size() == 0) ||
        ((scheduled_results.size() == 1) && (scheduled_results[0].schedule_groups.size() == 1))) {
      ori_sym_tiling_map.clear();
    } else {
      for (size_t j = 0; j < scheduled_results.size(); j++) {
        for (size_t k = 0; k < scheduled_results[j].schedule_groups.size(); k++) {
          for (auto graph : scheduled_results[j].schedule_groups[k].impl_graphs) {
            TilingProcessSymbolToTiling(graph, i, j, k, ori_sym_tiling_map);
          }
        }
      }
    }
  }
}

std::string TilingLib::GenImplGraphWorkspaceSize(const ascir::ImplGraph &graph, const std::string &tiling_data,
                                                 uint32_t index,
                                                 const std::unordered_map<std::string, std::string> &sym_map) const {
  std::stringstream ss;
  std::vector<ge::AscNodePtr> ws_nodes;
  ge::Expression ws_size = ge::Symbol(0);

  for (const auto &node : graph.GetAllNodes()) {
    if (IsOps<Workspace>(node)) {
      ws_nodes.push_back(node);
    }
  }

  ss << (index == 0U ? "    if (" : " else if(") << tiling_data << ".tiling_key == " << std::to_string(index) << ") {"
     << std::endl;
  ws_size = ascgen_utils::CalculateWorkspaceSize(ws_nodes);
  std::vector<ge::Expression> ori_symbols = ws_size.FreeSymbols();
  std::vector<std::pair<ge::Expression, ge::Expression>> sizes;
  for (auto &ori : ori_symbols) {
    if (!(ori.IsConstExpr())) {
      std::string tiling_var = tiling_data + "." + ge::SymbolicUtils::ToString(ori);
      ge::Expression tiling_sizevar = ge::Symbol(tiling_var.c_str());
      GELOGD("GenImplGraphWorkspaceSize make tiling var set[%s:%s]", ge::SymbolicUtils::ToString(ori).c_str(),
             tiling_var.c_str());
      sizes.emplace_back(std::make_pair(ori, tiling_sizevar));
    }
  }
  std::string ws_size_str = ge::SymbolicUtils::ToString(ws_size.Replace(sizes));

  ss << "      ws_size += " << ws_size_str << ";" << std::endl;
  ss << "    }" << std::endl;
  return ss.str();
}

std::string TilingLib::GenGetWorkspaceSizeFunc(const std::string &tiling,
                                               const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;

  std::unordered_map<std::string, std::string> ori_sym_tiling_map;
  TilingMappingSymbolToTiling(fused_schedule_result, ori_sym_tiling_map);

  ss << "uint32_t GetWorkspaceSize(const " << tiling << " &t) {" << std::endl;
  ss << "  using namespace optiling;" << std::endl;
  ss << "  uint32_t ws_size = 0;" << std::endl;
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); graph_id++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    if ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) && (scheduled_results.size() == 1) &&
        (scheduled_results[0].schedule_groups.size() == 1)) {
      auto schedule_graphs = scheduled_results[0].schedule_groups[0].impl_graphs;
      for (uint32_t i = 0; i < schedule_graphs.size(); i++) {
        ss << GenImplGraphWorkspaceSize(schedule_graphs[i], "t", i, ori_sym_tiling_map);
      }
    } else {
      for (uint32_t i = 0; i < scheduled_results.size(); i++) {
        auto schedule_groups = scheduled_results[i].schedule_groups;
        ss << (i == 0 ? "  if " : "  else if ") << "(t." << "graph" << std::to_string(graph_id)
           << "_tiling_key == " << std::to_string(i) << ") {" << std::endl;
        for (uint32_t j = 0; j < schedule_groups.size(); j++) {
          auto schedule_graphs = schedule_groups[j].impl_graphs;
          for (uint32_t k = 0; k < schedule_graphs.size(); k++) {
            std::string filed_name = "t.graph" + std::to_string(graph_id) + "_result" + std::to_string(i) + "_g" +
                                     std::to_string(j) + "_tiling_data";
            ss << GenImplGraphWorkspaceSize(schedule_graphs[k], filed_name, k, ori_sym_tiling_map);
          }
        }
        ss << "  }";
      }
    }
  }

  ss << std::endl;
  ss << "  ws_size = (ws_size + 512 - 1) / 512 * 512;" << std::endl;
  ss << "  return ws_size;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

void TilingLib::TilingSetShapeDim(std::stringstream &tiling_set_shape_dim, const std::string &var_define,
                                  const ascir::FusedScheduledResult &fused_schedule_result) const {
  for (size_t i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); i++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[i];
    if ((scheduled_results.size() == 0) ||
        ((scheduled_results.size() == 1) && (scheduled_results[0].schedule_groups.size() == 1))) {
      tiling_set_shape_dim << "  tiling->set_" << var_define << "(" << var_define << ");" << std::endl;
    } else {
      for (size_t j = 0; j < scheduled_results.size(); j++) {
        for (size_t k = 0; k < scheduled_results[j].schedule_groups.size(); k++) {
          if (scheduled_results[j].var_relations.find(k) != scheduled_results[j].var_relations.end()) {
            continue;
          }
          tiling_set_shape_dim << "  tiling->graph" << i << "_result" << j << "_g" << k << "_tiling_data" << ".set_"
                               << var_define << "(" << var_define << ");" << std::endl;
        }
      }
    }
  }
}

std::string TilingLib::GenPgoTilingFunc(const ascir::FusedScheduledResult& fused_schedule_result,
                                        const std::string& func,
                                        const std::string& tiling,
                                        codegen::PgoShapeStringStream &pgo_shape_dim, 
                                        bool is_inductor_scene) const {
    std::stringstream ss;
    // 生成 PgoAutofuseTiling 函数
    ss << GenPgoAutofuseTiling(fused_schedule_result, pgo_shape_dim, tiling, is_inductor_scene);
    // 生成 SavePGOSearchTilingDataFunc 函数
    ss << GenSavePGOSearchTilingDataFunc(fused_schedule_result, func, tiling);
    // 生成 SavePGOConfigTilingDataFunc 函数
    ss << GenSavePGOConfigTilingDataFunc(fused_schedule_result, func, tiling);

    // 生成 PgoByCoreNumTilingSearch函数
    ss << GenPgoTilingSearchByCoreNum(fused_schedule_result, pgo_shape_dim, tiling, is_inductor_scene);

    // 生成 PgoTilingSearch 函数
    ss << GenPgoTilingSearchPGO(fused_schedule_result, pgo_shape_dim, tiling, is_inductor_scene);

    ss << GenPgoTilingSearch(fused_schedule_result, pgo_shape_dim, tiling);

  return ss.str();
}

std::string TilingLib::GenPgoAutofuseTiling(const ascir::FusedScheduledResult &fused_schedule_result,
                                            codegen::PgoShapeStringStream &pgo_shape_dim,
                                            const std::string &tiling, bool is_inductor_scene) const {
  std::stringstream ss;

  ss << "extern \"C\" int64_t PgoAutofuseTiling(char* config_file, ";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " ResLimit *res_limit = nullptr)" << std::endl;
  ss << "{" << std::endl;

  ss << " const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;" << std::endl;
  ss << pgo_shape_dim.tiling_set_shape_dim.str();
  ss << "  tiling->set_block_dim(limit->aiv_num);" << std::endl;
  ss << "  tiling->set_ub_size(limit->ub_size - 256);" << std::endl;
  ss << "  if (!PGOGetTilingKey(config_file, *tiling)) {" << std::endl;
  ss << "    if (!optiling::GetTiling(*tiling, -1)) {" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;

  ss << "  *blockDim = tiling->get_block_dim();" << std::endl;
  ss << "  using namespace optiling;" << std::endl;
  ss << "  *workspaceSize = GetWorkspaceSize(*tiling);" << std::endl;
  if (!is_inductor_scene) {
    ss << "  *workspaceSize += 16 * 1024 * 1024;" << std::endl;
  }
  ss << std::endl;

  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenProfilingAllTilingData(std::string tiling_data_list_name,
                                                 std::string tiling_data_perf_list_name,
                                                 const ascir::FusedScheduledResult& fused_schedule_result,
                                                 bool is_inductor_scene) const {
  std::stringstream ss;
  ss << "    double out_cost = DBL_MAX;" << std::endl;

  ss << "    for (auto tiling_data_item :" <<  tiling_data_list_name <<" ) { " <<std::endl;
  ss << "        *workspaceSize = GetWorkspaceSize(tiling_data_item);" << std::endl;
  if (!is_inductor_scene) {
    ss << "        *workspaceSize += 16 * 1024 * 1024;" << std::endl;
  }
  ss << "        g_prof_callback(";
  ss << PGOSearchFuncInputOutputCall(fused_schedule_result);
  ss << "stream, *workspaceSize, &tiling_data_item, &out_cost);" << std::endl;
  ss << "        AutofuseTilingDataPerf tiling_data_perf;" << std::endl;
  ss << "        tiling_data_perf.tiling_data = tiling_data_item;" << std::endl;
  ss << "        tiling_data_perf.best_perf = out_cost;" << std::endl;
  ss << "        " << tiling_data_perf_list_name <<".push_back(tiling_data_perf);" << std::endl;
  ss << "    }" << std::endl;

  return ss.str();
}

std::string TilingLib::GenPgoTilingSearchByCoreNum(const ascir::FusedScheduledResult& fused_schedule_result,
                                                   codegen::PgoShapeStringStream &pgo_shape_dim, const std::string &tiling,
													                         bool is_inductor_scene) const {
  std::stringstream ss;
  ss << "extern \"C\" int64_t PgoTilingSearchByCoreNum(char* search_file, char* config_file, ";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " ResLimit *res_limit = nullptr, ";
  ss << PGOSearchFuncInputOutputDef(fused_schedule_result);
  ss << "void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback prof_batch_callback=nullptr)" << std::endl;
  ss << "{" << std::endl;
  ss << "    g_prof_callback = prof_callback;" << std::endl;
  ss << "    const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;" << std::endl;
  ss << pgo_shape_dim.tiling_set_shape_dim.str();
  ss << "  double best_perf = DBL_MAX;" << std::endl;
  ss << "  uint32_t max_block_dim = limit->aiv_num;" << std::endl;
  ss << GenGetMaxBlockDimFromInput();
  ss << "    using namespace optiling;" << std::endl;
  ss << "    std::vector<AutofuseTilingData> tiling_data_list;" << std::endl;
  ss << "    std::vector<AutofuseTilingDataPerf> tiling_data_perf_list;" << std::endl;
  ss << "    double axeorder_cost = DBL_MAX;" << std::endl;
  ss << "  AutofuseTiling(";
  ss << pgo_shape_dim.shape_dim_use.str();
  ss << GenGetAutoFuseTilingInput(is_inductor_scene);
  ss << "      g_prof_callback(";
  ss << PGOSearchFuncInputOutputCall(fused_schedule_result);
  ss << "stream, *workspaceSize, tiling, &axeorder_cost);" << std::endl;
  ss << "      AutofuseTilingDataPerf tiling_data_axereorder_perf;" << std::endl;
  ss << "      tiling_data_axereorder_perf.tiling_data = *tiling;" << std::endl;
  ss << "      tiling_data_axereorder_perf.best_perf = axeorder_cost;" << std::endl;
  ss << "      tiling_data_perf_list.push_back(tiling_data_axereorder_perf);" << std::endl;

  ss << "  g_enable_auto_tune = true;" << std::endl;
  ss << "  g_ub_threshold = 0;" << std::endl;
  ss << "  g_corenum_threshold = 1.0;" << std::endl;

  ss << "    if (!optiling::PGOByCoreNumSearchTilingKey(tiling_data_list, tiling, max_block_dim)) {" << std::endl;
  ss << "        return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << GenProfilingAllTilingData("tiling_data_list", "tiling_data_perf_list", fused_schedule_result, is_inductor_scene);
  ss << "    best_perf = DBL_MAX;" << std::endl;
  ss << "    SavePGOSearchTilingData(search_file, tiling_data_perf_list);" << std::endl;
  ss << "    SavePGOConfigTilingData(config_file, tiling_data_perf_list, best_perf);" << std::endl;
  ss << "    return 0;"<<std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TilingLib::GenPgoTilingSearch(const ascir::FusedScheduledResult& fused_schedule_result,
                                          codegen::PgoShapeStringStream &pgo_shape_dim, const std::string &tiling) const {
  std::stringstream ss;

  ss << "extern \"C\" int64_t PgoTilingSearch(char* search_file, char* config_file, ";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " ResLimit *res_limit = nullptr, ";
  ss << PGOSearchFuncInputOutputDef(fused_schedule_result);
  ss << "void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback "
        "prof_batch_callback=nullptr)"
     << std::endl;
  ss << "{" << std::endl;
  ss << "  int32_t pgo_type;" << std::endl;
  ss << "  const char* var = std::getenv(\"EXPERIMENTAL_AUTOFUSE_PGO_BY_CORENUM\");" << std::endl;
  ss << "  if (var != nullptr) {" << std::endl;
  ss << "    pgo_type = std::stoi(var);" << std::endl;
  ss << "  } else {" << std::endl;
  ss << "    pgo_type = 0;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  g_prof_callback = prof_callback;" << std::endl;
  ss << "  g_prof_batch_callback = prof_batch_callback;" << std::endl;
  ss << "  if (pgo_type == 0) {" << std::endl;
  ss << "    PgoTilingSearchPGO(search_file, config_file, " << pgo_shape_dim.shape_dim_use.str() << " tiling, workspaceSize, blockDim, res_limit, ";
  ss <<  PGOSearchFuncInputOutputCall(fused_schedule_result) << "stream, g_prof_callback, g_prof_batch_callback);" << std::endl;
  ss << "  } else if (pgo_type == 1) {" <<std::endl;
  ss << "    PgoTilingSearchByCoreNum(search_file, config_file, " << pgo_shape_dim.shape_dim_use.str() << " tiling, workspaceSize, blockDim, res_limit, ";
  ss <<  PGOSearchFuncInputOutputCall(fused_schedule_result) << "stream, g_prof_callback, g_prof_batch_callback);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenGetMaxBlockDimFromInput() const {
  std::stringstream ss;
  ss << "  const char* var = std::getenv(\"EXPERIMENTAL_AUTOFUSE_PGO_MAX_CORENUM\");" << std::endl;
  ss << "  if (var != nullptr) {" << std::endl;
  ss << "    auto max_core_num = std::stoi(var);" << std::endl;
  ss << "    tiling->set_block_dim(max_core_num);" << std::endl;
  ss << "    max_block_dim = max_core_num;" << std::endl;
  ss << "  }" << std::endl;
  return ss.str();
}

std::string TilingLib::GenGetAutoFuseTilingInput(bool is_inductor_scene) const {
  std::stringstream ss;
  ss << "tiling, workspaceSize, blockDim, ";
  if (is_inductor_scene) {
      ss << "res_limit);" << std::endl;
  } else {
      ss << "limit->aiv_num, limit->ub_size - 256);" << std::endl;
  }

  return ss.str();
}

std::string TilingLib::GenPgoTilingSearchPGO(const ascir::FusedScheduledResult& fused_schedule_result,
                                             codegen::PgoShapeStringStream &pgo_shape_dim, const std::string &tiling, 
                                             bool is_inductor_scene) const {
  std::stringstream ss;

  ss << "extern \"C\" int64_t PgoTilingSearchPGO(char* search_file, char* config_file, ";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " ResLimit *res_limit = nullptr, ";
  ss << PGOSearchFuncInputOutputDef(fused_schedule_result);
  ss << "void* stream=nullptr, ProfilingCallback prof_callback=nullptr, ProfilingBatchCallback prof_batch_callback=nullptr)" << std::endl;
  ss << "{" << std::endl;

  ss << " const ResLimit *limit = (res_limit == nullptr) ? &g_no_limit_res : res_limit;" << std::endl;
  ss << "  std::vector<AutofuseTilingDataPerf> tiling_data_list;" << std::endl;
  ss << "  tiling->set_block_dim(limit->aiv_num);" << std::endl;
  ss << pgo_shape_dim.tiling_set_shape_dim.str();
  ss << "  double best_perf = DBL_MAX;" << std::endl;
  ss << "  uint32_t max_block_dim = limit->aiv_num;" << std::endl;
  ss << GenGetMaxBlockDimFromInput();
  ss << "  AutofuseTiling(";
  ss << pgo_shape_dim.shape_dim_use.str();
  ss << GenGetAutoFuseTilingInput(is_inductor_scene);                                              
  ss << "  g_prof_callback = prof_callback;" << std::endl;
  ss << "  g_prof_batch_callback = prof_batch_callback;" << std::endl;
  ss << "  g_prof_callback(";
  ss << PGOSearchFuncInputOutputCall(fused_schedule_result);
  ss << "stream, *workspaceSize, tiling, &best_perf);" << std::endl;
  ss << "  if (optiling::IsEqual(best_perf, DBL_MAX)) {" << std::endl;
  ss << "      std::cerr << \"axesreorder solution get perf failed \" << best_perf << std::endl;" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  AutofuseTilingDataPerf tiling_perf;" << std::endl;
  ss << "  tiling_perf.tiling_data = *tiling;" << std::endl;
  ss << "  tiling_perf.best_perf = best_perf;" << std::endl;
  ss << "  tiling_data_list.push_back(tiling_perf);" << std::endl;
  ss << "  std::cerr << \"axesreorder solution base perf is \" << best_perf << std::endl;" << std::endl;
  ss << "  if (!optiling::PGOSearchTilingKey(tiling_data_list, *tiling, -1, tiling, ";
  ss << PGOSearchFuncInputOutputCall(fused_schedule_result);
  ss << "stream, *workspaceSize, best_perf)) {" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (optiling::IsEqual(best_perf, DBL_MAX)) {" << std::endl;
  ss << "      std::cerr << \"pgo solution get perf failed \" << best_perf << std::endl;" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  SavePGOSearchTilingData(search_file, tiling_data_list);" << std::endl;
  ss << "  SavePGOConfigTilingData(config_file, tiling_data_list, best_perf);" << std::endl;
  ss << "  std::cerr << \"pgo solution best perf is \" << best_perf << std::endl;" << std::endl;
  ss << std::endl;

  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenGetResLimitStru(void) const {
  std::stringstream ss;
  ss << "struct ResLimit {" << std::endl;
  ss << "  uint32_t valid_num = 0;" << std::endl;
  ss << "  uint32_t aiv_num = 0;" << std::endl;
  ss << "  uint32_t aic_num = 0;" << std::endl;
  ss << "  uint32_t ub_size = 0;" << std::endl;
  ss << "  uint32_t resv[10];" << std::endl;
  ss << "};" << std::endl;

  ss << "constexpr ResLimit g_no_limit_res = {1, 48, 0, 192 * 1024, {}};" << std::endl;

  return ss.str();
}

std::string TilingLib::GenTilingFuncForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                const std::string func, const std::string tiling) const {
  std::stringstream ss;
  codegen::PgoShapeStringStream pgo_shape_dim;

  for (auto vars : fused_schedule_result.origin_vars) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      pgo_shape_dim.shape_dim_def << "uint32_t " << var_define << ", ";
      pgo_shape_dim.shape_dim_use << var_define << ", ";
      TilingSetShapeDim(pgo_shape_dim.tiling_set_shape_dim, var_define, fused_schedule_result);
    }
  }

  ss << GenGetResLimitStru();
  // AutofuseTiling
  ss << "extern \"C\" int64_t " << func << "(";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " ResLimit *res_limit = nullptr)" << std::endl;
  ss << "{" << std::endl;

  ss << " const ResLimit *limit = (res_limit == nullptr || res_limit->aiv_num == 0) ? &g_no_limit_res : res_limit;"
     << std::endl;

  // Use first input shape pass all size variable value
  ss << pgo_shape_dim.tiling_set_shape_dim.str();
  ss << "  tiling->set_block_dim(limit->aiv_num);" << std::endl;
  ss << "  tiling->set_ub_size(limit->ub_size - 256);" << std::endl;
  ss << "  if (!optiling::GetTiling(*tiling, -1)) {return -1;}" << std::endl;
  ss << "  *blockDim = tiling->get_block_dim();" << std::endl;  // Only consider 48 for now
  ss << "  using namespace optiling;" << std::endl;
  ss << "  *workspaceSize = GetWorkspaceSize(*tiling);" << std::endl;
  ss << std::endl;

  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  // PGOGetTilingKey
  ss << GenPGOGetTilingKey(tiling);

  // PgoAutofuseTiling
  ss << GenPgoTilingFunc(fused_schedule_result, func, tiling, pgo_shape_dim, true);

  return ss.str();
}

std::string TilingLib::GenPGOGetTilingKey(const std::string tiling) const {
  std::stringstream ss;
  ss << "bool PGOGetTilingKey(char* config_file, " << tiling << " &tiling_data) {" << std::endl;
  ss << "  static int best_config = 0;" << std::endl;
  ss << "  static " + tiling + " best_tiling;" << std::endl;
  ss << "  if (best_config == 0) {" << std::endl;
  ss << "    std::ifstream inFile(config_file);" << std::endl;
  ss << "    if (!inFile.is_open()) {" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"failed to open or not exist: %s.\", config_file);" << std::endl;
  ss << "      return false;\n    }" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"[Start to use tiling result]: %s.\", config_file);" << std::endl;
  ss << "    std::string line;\n    // first line: 0:read everytime; 1:read first time" << std::endl;
  ss << "    std::getline(inFile, line);" << std::endl;
  ss << "    std::istringstream iss0(line);" << std::endl;
  ss << "    int flag = -1;\n    iss0 >> flag;" << std::endl;
  ss << "    best_config = flag;" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"best_config %d.\", flag);" << std::endl;
  ss << "    // second line: byte_size value;" << std::endl;
  ss << "    std::getline(inFile, line);" << std::endl;
  ss << "    if (line.find('#') != std::string::npos) {" << std::endl;
  ss << "        line = line.substr(0, line.find('#'));" << std::endl;
  ss << "    }" << std::endl;
  ss << "    std::istringstream iss1(line);" << std::endl;
  ss << "    std::string byte_size, value;" << std::endl;
  ss << "    char* ptr = (char*)&tiling_data;" << std::endl;
  ss << "    while (std::getline(iss1, byte_size, ' ') && std::getline(iss1, value, ';')) {" << std::endl;
  ss << "      int size = std::stoi(byte_size);" << std::endl;
  ss << "      uint64_t number = std::stoull(value);" << std::endl;
  ss << "      if (size == 4) {" << std::endl;
  ss << "        (*(int*)ptr) = (int)number;" << std::endl;
  ss << "      } else if (size == 8) {" << std::endl;
  ss << "        (*(uint64_t*)ptr) = number;" << std::endl;
  ss << "      } else if (size == 2) {" << std::endl;
  ss << "        (*(short*)ptr) = (short)number;" << std::endl;
  ss << "      } else if (size == 1) {" << std::endl;
  ss << "        (*(char*)ptr) = (char)number;" << std::endl;
  ss << "      }" << std::endl;
  ss << "      ptr += size;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    inFile.close();" << std::endl;
  ss << "    if (best_config == 1) {" << std::endl;
  ss << "      best_tiling = tiling_data;" << std::endl;
  ss << "    }" << std::endl;
  ss << "  } else {" << std::endl;
  ss << "    tiling_data = best_tiling;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "" << std::endl;
  return ss.str();
}

std::string TilingLib::GenSavePGOSearchTilingDataFunc(const ascir::FusedScheduledResult &fused_schedule_result,
                                                      const std::string func, const std::string tiling) const {
  std::stringstream ss;

  // SavePGOSearchTilingData
  ss << "void SavePGOSearchTilingData(char* search_file, ";
  ss << "std::vector<" << tiling << "Perf>& tiling_data_list, std::ios::openmode mode = std::ios::out) {" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"SavePGOSearchTilingData to file:%s.\", search_file);" << std::endl;
  ss << "  std::ofstream out_file(search_file, mode);" << std::endl;
  ss << "  if (!out_file.is_open()) {" << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"Failed to open file:%s.\", search_file);" << std::endl;
  ss << "    return;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  for (auto item = tiling_data_list.rbegin(); item != tiling_data_list.rend(); ++item) {" << std::endl;
  ss << "    auto it = &item->tiling_data;" << std::endl;
  ss << "    out_file << sizeof(it->block_dim) << \" \" << it->block_dim << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->corenum) << \" \" << it->corenum << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->ub_size) << \" \" << it->ub_size << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->hbm_size) << \" \" << it->hbm_size << \";\";" << std::endl;

  GenSavePGOSingleAndMultiGroup(fused_schedule_result, ss);

  ss << "    out_file << \" # \" << item->best_perf;" << std::endl;
  ss << "    out_file << std::endl;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  out_file.close();" << std::endl;
  ss << std::endl;

  ss << "  return;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenSavePGOConfigTilingDataFunc(const ascir::FusedScheduledResult &fused_schedule_result,
                                                      const std::string func, const std::string tiling) const {
  std::stringstream ss;

  // SavePGOConfigTilingData
  ss << "void SavePGOConfigTilingData(char* file, ";
  ss << "std::vector<AutofuseTilingDataPerf>"
     << "& tiling_data_list, double best_perf, std::ios::openmode mode = std::ios::out) {" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"SavePGOConfigTilingData to file:%s.\", file);" << std::endl;
  ss << "  std::ofstream out_file(file, mode);" << std::endl;
  ss << "  if (!out_file.is_open()) {" << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"Failed to open file:%s.\", file);" << std::endl;
  ss << "    return;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  for (auto item : tiling_data_list) {" << std::endl;
  ss << "      if (item.best_perf < best_perf) { " << std::endl;
  ss << "        best_perf = item.best_perf;" << std::endl;
  ss << "      }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  out_file << \"1\" << std::endl;" << std::endl;
  ss << "  for (auto item = tiling_data_list.rbegin(); item != tiling_data_list.rend(); ++item) {" << std::endl;
  ss << "     auto it = &item->tiling_data;" << std::endl;
  ss << "     if (optiling::IsEqual(item->best_perf, best_perf)) { " << std::endl;
  ss << "    out_file << sizeof(it->block_dim) << \" \" << it->block_dim << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->corenum) << \" \" << it->corenum << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->ub_size) << \" \" << it->ub_size << \";\";" << std::endl;
  ss << "    out_file << sizeof(it->hbm_size) << \" \" << it->hbm_size << \";\";" << std::endl;

  GenSavePGOSingleAndMultiGroup(fused_schedule_result, ss);

  ss << "    out_file << \" # \" << best_perf;" << std::endl;
  ss << "    out_file << std::endl;" << std::endl;
  ss << "    break;" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  out_file.close();" << std::endl;
  ss << std::endl;

  ss << "  return;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

void TilingLib::GenSavePGOSingleAndMultiGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                              std::stringstream &ss) const {
  if ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) &&
      (fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1) &&
      (fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1)) {
    ss << "    out_file << sizeof(it->tiling_key) << \" \" << it->tiling_key << \";\";" << std::endl;
    GenSavePGOSingleGroup(fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0], ss);
  } else {
    for (int i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); i++) {
      std::string tiling_key_name = "graph" + std::to_string(i) + "_tiling_key";
      ss << "    out_file << sizeof(it->" << tiling_key_name << ") << \" \" << it->" << tiling_key_name << " << \";\";"
         << std::endl;
    }
    for (int i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); i++) {
      auto schedule_results = fused_schedule_result.node_idx_to_scheduled_results[i];
      auto results_size = schedule_results.size();
      for (auto j = 0; j < results_size; j++) {
        GenSavePGOProcessMultiGroup(i, j, schedule_results[j].schedule_groups, ss);
      }
    }
  }
}

void codegen::TilingLib::GenTqueTbufTmpBufFuncSingleGroup(const std::set<int64_t>& q_ids, const std::set<int64_t>& b_ids, 
                                               const std::set<std::string>& tmp_tbuf_names, std::stringstream& ss) const {
  std::string tmp_q_name;
  std::string tmp_b_name;
  std::string tmp_t_buf_name;
  for (const auto& q_id : q_ids) {
    if (q_id < 0) {
      continue;
    }
    tmp_q_name = "it->q" + std::to_string(q_id) + "_size";
    ss << "    out_file << sizeof(" << tmp_q_name << ") << \" \" << " << tmp_q_name << " << \";\";" << std::endl;
  }
  for (const auto& b_id : b_ids) {
    if (b_id < 0) {
      continue;
    }
    tmp_b_name = "it->b" + std::to_string(b_id) + "_size";
    ss << "    out_file << sizeof(" << tmp_b_name << ") << \" \" << " << tmp_b_name << " << \";\";" << std::endl;
  }
  for (const auto& tmp_tbuf_name : tmp_tbuf_names) {
    tmp_t_buf_name = "it->" + tmp_tbuf_name + "_size";
    ss << "    out_file << sizeof(" << tmp_t_buf_name << ") << \" \" << " << tmp_t_buf_name << " << \";\";" << std::endl;
  }
}

void TilingLib::GenSavePGOSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss) const {
  std::unordered_set<std::string> size_var_names;
  std::set<int64_t> q_ids;
  std::set<int64_t> b_ids;
  std::set<std::string> tmp_tbuf_names;
  for (auto graph : schedule_group.impl_graphs) {
    for (auto size : graph.GetAllSizeVar()) {
      if (size->expr.IsConstExpr()) {
        continue;
      }
      std::string item_name = std::string(size->expr.Str().get());
      if (size_var_names.find(item_name) == size_var_names.end()) {
        ss << "    out_file << sizeof(it->" << item_name << ") << \" \" << it->" << item_name << " << \";\";"
           << std::endl;
        size_var_names.emplace(std::string(size->expr.Str().get()));
      }
    }
    TilingData::GetTqueAndTbufId(graph, q_ids, b_ids);
    TilingData::GetTmpBufName(graph, tmp_tbuf_names);
  }
  GenTqueTbufTmpBufFuncSingleGroup(q_ids, b_ids, tmp_tbuf_names, ss);
}

void TilingLib::GenTqueTbufTmpBufFuncMultiGroup(const std::set<int64_t>& q_ids, const std::set<int64_t>& b_ids, 
                                      const std::set<std::string>& tmp_tbuf_names, const std::string& filed_name,
                                      std::stringstream& ss) const {
  std::string tmp_q_name;
  std::string tmp_b_name;
  std::string tmp_t_buf_name;
  for (const auto& q_id : q_ids) {
    if (q_id < 0) {
      continue;
    }
    tmp_q_name = "it->" + filed_name + ".q" + std::to_string(q_id) + "_size";
    ss << "    out_file << sizeof(" << tmp_q_name << ") << \" \" << " << tmp_q_name << " << \";\";" << std::endl;
  }
  for (const auto& b_id : b_ids) {
    if (b_id < 0) {
      continue;
    }
    tmp_b_name = "it->" + filed_name + ".b" + std::to_string(b_id) + "_size";
    ss << "    out_file << sizeof(" << tmp_b_name << ") << \" \" << " << tmp_b_name << " << \";\";" << std::endl;
  }
  for (const auto& tmp_tbuf_name : tmp_tbuf_names) {
    tmp_t_buf_name = "it->" + filed_name + "." + tmp_tbuf_name + "_size";
    ss << "    out_file << sizeof(" << tmp_t_buf_name << ") << \" \" << " << tmp_t_buf_name << " << \";\";" << std::endl;
  }
}

void TilingLib::GenSavePGOProcessMultiGroup(uint64_t graph_id, uint64_t result_id,
                                            const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                            std::stringstream &ss) const {
  const std::string &class_name = "TilingData";
  for (uint64_t i = 0; i < schedule_groups.size(); i++) {
    std::set<int64_t> q_ids;
    std::set<int64_t> b_ids;
    std::set<std::string> tmp_tbuf_names;
    std::string filed_name = "graph" + std::to_string(graph_id) + "_result" + std::to_string(result_id) + "_g" +
                             std::to_string(i) + "_tiling_data";
    std::unordered_set<std::string> size_var_names;
    ss << "    out_file << sizeof(it->" + filed_name + ".block_dim) << \" \" << it->" + filed_name +
              ".block_dim << \";\";"
       << std::endl;
    ss << "    out_file << sizeof(it->" + filed_name + ".corenum) << \" \" << it->" + filed_name + ".corenum << \";\";"
       << std::endl;
    ss << "    out_file << sizeof(it->" + filed_name + ".ub_size) << \" \" << it->" + filed_name + ".ub_size << \";\";"
       << std::endl;
    ss << "    out_file << sizeof(it->" + filed_name + ".hbm_size) << \" \" << it->" + filed_name +
              ".hbm_size << \";\";"
       << std::endl;
    ss << "    out_file << sizeof(it->" + filed_name + ".tiling_key) << \" \" << it->" + filed_name +
              ".tiling_key << \";\";"
       << std::endl;
    for (auto graph : schedule_groups[i].impl_graphs) {
      for (auto size : graph.GetAllSizeVar()) {
        if (size->expr.IsConstExpr()) {
          continue;
        }
        std::string item_name = std::string(size->expr.Str().get());
        if (size_var_names.find(item_name) == size_var_names.end()) {
          ss << "    out_file << sizeof(it->" << filed_name << "." << item_name << ") << \" \" << it->" << filed_name
             << "." << item_name << " << \";\";" << std::endl;
          size_var_names.emplace(item_name);
        }
      }
      TilingData::GetTqueAndTbufId(graph, q_ids, b_ids);
      TilingData::GetTmpBufName(graph, tmp_tbuf_names);
    }
    GenTqueTbufTmpBufFuncMultiGroup(q_ids, b_ids, tmp_tbuf_names, filed_name, ss);
  }
  return;
}

std::string TilingLib::GenTilingFunc(const std::map<std::string, std::string> &shape_info,
                                     const ascir::FusedScheduledResult &fused_schedule_result, const std::string func,
                                     const std::string tiling) const {
  std::stringstream ss;
  codegen::PgoShapeStringStream pgo_shape_dim;

  for (auto vars : fused_schedule_result.origin_vars) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim参数和tiling set shape dim匹配
        pgo_shape_dim.shape_dim_def << "uint32_t " << var_define << ", ";
        pgo_shape_dim.shape_dim_use << var_define << ", ";
        TilingSetShapeDim(pgo_shape_dim.tiling_set_shape_dim, var_define, fused_schedule_result);
      }
    }
  }
  ss << GenGetResLimitStru();
  // AutofuseTiling
  ss << "extern \"C\" int64_t " << func << "(";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << tiling << "* tiling, uint32_t* workspaceSize, uint32_t *blockDim,";
  ss << " uint32_t aiv_num, uint32_t ub_size)" << std::endl;
  ss << "{" << std::endl;

  // Use first input shape pass all size variable value
  ss << pgo_shape_dim.tiling_set_shape_dim.str();
  ss << "  tiling->set_block_dim(aiv_num);" << std::endl;
  ss << "  tiling->set_ub_size(ub_size);" << std::endl;
  ss << "  if (!optiling::GetTiling(*tiling, -1)) {" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  *blockDim = tiling->get_block_dim();" << std::endl;  // Only consider 48 for now
  ss << "  *workspaceSize = GetWorkspaceSize(*tiling);" << std::endl;
  ss << "  *workspaceSize += 16 * 1024 * 1024;" << std::endl;
  ss << std::endl;

  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  // PGOGetTilingKey
  ss << GenPGOGetTilingKey(tiling);
  // PgoAutofuseTiling
  ss << GenPgoTilingFunc(fused_schedule_result, func, tiling, pgo_shape_dim, false);

  return ss.str();
}

static void GetTilingParse(std::string &tiling_parse, int &vector_core_num) {
  std::stringstream ss;
  ss << "struct AfTilingParseData{" << std::endl;
  ss << " uint32_t aiv_num;" << std::endl;
  ss << " uint64_t ub_size;" << std::endl;
  ss << "};" << std::endl;

  ss << "extern \"C\" ge::graphStatus TilingParse(gert::SymbolTilingParseContext *context) {" << std::endl;
  ss << " auto platform = context->GetPlatFormInfos();" << std::endl;
  ss << " if (platform == nullptr) {" << std::endl;
  ss << " return ge::GRAPH_FAILED;" << std::endl;
  ss << " }" << std::endl;
  ss << " auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);" << std::endl;
  ss << " uint32_t platform_core_num = ascendc_platform.GetCoreNumAiv();" << std::endl;

  ss << " uint32_t aiv_num = 0;" << std::endl;
  ss << " uint64_t ub_size = (184 * 1024);" << std::endl;
  if (vector_core_num == 0) {
    ss << " aiv_num = platform_core_num;" << std::endl;
  } else {
    ss << " aiv_num = std::min(platform_core_num, static_cast<uint32_t>(" << vector_core_num << "));" << std::endl;
  }

  ss << " ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);" << std::endl;

  ss << " auto extend_context = reinterpret_cast<gert::KernelContext *>(context);" << std::endl;
  ss << " auto tiling_parse_data_av = extend_context->GetOutput(0);" << std::endl;
  ss << " if (tiling_parse_data_av == nullptr) {" << std::endl;
  ss << " return ge::GRAPH_FAILED;" << std::endl;
  ss << " }" << std::endl;
  ss << " auto tiling_parse_data_ptr = new (std::nothrow) uint8_t[sizeof(AfTilingParseData)];" << std::endl;
  ss << " if (tiling_parse_data_ptr == nullptr) {" << std::endl;
  ss << " return ge::GRAPH_FAILED;" << std::endl;
  ss << " }" << std::endl;
  ss << " tiling_parse_data_av->SetWithDefaultDeleter<uint8_t[]>(tiling_parse_data_ptr);" << std::endl;

  ss << " auto tiling_parse_data = extend_context->GetOutputPointer<AfTilingParseData *>(0);" << std::endl;
  ss << " (*tiling_parse_data)->aiv_num = aiv_num;" << std::endl;
  ss << " (*tiling_parse_data)->ub_size = ub_size;" << std::endl;
  ss << " return ge::GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;
  tiling_parse = ss.str();
}

std::string TilingLib::GenExternTilingFunc(const ascir::FusedScheduledResult &fused_schedule_result,
                                           const std::map<std::string, std::string> &shape_info, const std::string func,
                                           const std::string tiling,
                                           const std::string &core_num) const {
  std::stringstream ss;
  std::stringstream shape_dim_def;
  std::stringstream shape_dim_param;
  std::string extern_c = "extern \"C\"";
  std::string tiling_context = R"(
namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
        auto *tensor = GetInputPointer<gert::Tensor>(data_index + 1);
        if (tensor == nullptr) {
          return nullptr;
        }
        return tensor;
      }
  };

  class SymbolTilingParseContext : public KernelContext {
    public:
      fe::PlatFormInfos *GetPlatFormInfos() const {
        auto platform = GetInputValue<fe::PlatFormInfos *>(0);
        if (platform == nullptr) {
          return nullptr;
        }
        return platform;
      }
  };
})";
  for (auto vars : fused_schedule_result.origin_vars) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim 定义赋值和传参匹配
        shape_dim_def << "  auto " << it->first << " = " << it->second << ";" << std::endl;
        shape_dim_param << it->first << ", ";
      }
    }
  }
  ss << tiling_context << std::endl;
  std::string tiling_parse_def;
  int vector_core_num = std::atoi(core_num.c_str());
  GetTilingParse(tiling_parse_def, vector_core_num);
  ss << tiling_parse_def << std::endl;
  ss << extern_c << " ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)" << std::endl;
  ss << "{" << std::endl;
  if (!IsEmptyTensorSence(fused_schedule_result)) {
    ss << "  auto extend_context = reinterpret_cast<const gert::KernelContext *>(context);" << std::endl;
    ss << "  auto input_data_num =  extend_context->GetInputValue<size_t>(0U);" << std::endl;
    ss << "  auto parse = extend_context->GetInputValue<AfTilingParseData*>(input_data_num + 1);" << std::endl;
    ss << shape_dim_def.str();
    ss << "  auto tiling_data =  context->GetTilingData<" << tiling << ">();" << std::endl;
    ss << "  uint32_t workspace_size;" << std::endl;
    ss << "  uint32_t block_dim;" << std::endl;
    ss << "  auto ret = " << func << "(";
    ss << shape_dim_param.str();
    ss << "tiling_data, &workspace_size, &block_dim, parse->aiv_num, (uint32_t)parse->ub_size);" << std::endl;
    ss << "  context->SetBlockDim(block_dim);" << std::endl;
    ss << "  *context->GetWorkspaceSizes(1) = workspace_size;" << std::endl;
    ss << "  return ret;" << std::endl;
  } else {
    ss << "  context->SetBlockDim(1);" << std::endl;
    ss << "  *context->GetWorkspaceSizes(1) = 0;" << std::endl;
    ss << "  return ge::GRAPH_SUCCESS;" << std::endl;
  }
  ss << "}" << std::endl;
  return ss.str();
}

std::string TilingLib::GenGetTilingSizeFunc(const std::string graph_name, const std::string tiling) const {
  std::stringstream ss;
  GELOGI("start %s Gen GetTilingDataSize function", graph_name.c_str());
  ss << "extern \"C\" size_t GetTilingDataSize()" << std::endl;
  ss << "{" << std::endl;
  ss << "  return sizeof(" << tiling << ");" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::ExternFunctionDeclare(const ascir::FusedScheduledResult &fused_schedule_result,
                                             const std::string tiling) const {
  std::string graph_name = CamelToLowerSneak(fused_schedule_result.fused_graph_name.GetString());
  std::string extern_c = "extern \"C\"";
  std::stringstream ss;

  ss << extern_c << " uint32_t aclrtlaunch_" << graph_name << "(...);" << std::endl;
  ss << "void init_" << graph_name << "(void)" << std::endl;
  ss << "{  aclrtlaunch_" << graph_name << "(0);  }" << std::endl;
  // 此处Ascend框架适配后放开
  ss << extern_c << " int64_t AutofuseLaunch(uint32_t blockDim, void* stream, ";
  ss << PGOSearchFuncInputOutputCallBackDef(fused_schedule_result);
  ss << "void* workspace, AutofuseTilingData* tiling_data)" << std::endl;
  ss << "{" << std::endl;
  ss << "  return aclrtlaunch_" << graph_name << "(blockDim, stream, ";
  ss << PGOSearchFuncInputOutputCall(fused_schedule_result);
  ss << "workspace, ";
  ss << "(" << tiling << "*)tiling_data);" << std::endl;
  ss << "}" << std::endl;

  // 二级指针方式 launch
  ss << extern_c << " uint32_t AutofuseLaunchV2"
     << "(uint32_t blockDim, void* stream, void** input_data, int32_t input_num, void** output_data, int32_t output_num"
     << ", void* workspace, void* tiling_data)" << std::endl;
  ss << "{" << std::endl;
  ss << " return aclrtlaunch_" << graph_name << "(blockDim, stream, ";
  int index = 0;
  for (auto input : fused_schedule_result.input_nodes) {
    ss << "input_data[" << index++ << "], ";
  }
  index = 0;
  for (auto node : fused_schedule_result.output_nodes) {
    if (IsOps<Output>(node)) {
      ss << "output_data[" << index++ << "], ";
    }
  }
  ss << "workspace, ";
  ss << "(" << tiling << "*)tiling_data);" << std::endl;
  ss << "}" << std::endl;

  // 生成判断是否为静态shape的接口
  bool is_static = IsStaticSchedResult(fused_schedule_result);
  ss << GenCheckStaticShapeFunc(is_static);
  return ss.str();
}

std::string TilingLib::PGOProfilingCallbackDef(const ascir::FusedScheduledResult &fused_schedule_result,
                                               const std::string tiling) const {
  std::stringstream ss;

  ss << "#include <cfloat>" << std::endl;
  ss << "#include <vector>" << std::endl;
  ss << std::endl;
  ss << "typedef long int (*ProfilingCallback)(";
  ss << PGOSearchFuncInputOutputCallBackDef(fused_schedule_result);
  ss << "void* stream, uint32_t workspaceSize, " << tiling << "* tiling_data, double* cost_time);" << std::endl;
  ss << "static ProfilingCallback g_prof_callback = nullptr;" << std::endl;
  ss << "typedef long int (*ProfilingBatchCallback)(";
  ss << PGOSearchFuncInputOutputCallBackDef(fused_schedule_result);
  ss << "void* stream, uint32_t workspaceSize, std::vector<AutofuseTilingDataPerf> *profiles);" << std::endl;
  ss << "static ProfilingBatchCallback g_prof_batch_callback = nullptr;" << std::endl;
  ss << std::endl;
  ss << "static bool g_enable_auto_tune = false;" << std::endl;
  ss << "static double g_ub_threshold = 0.2;" << std::endl;
  ss << "static double g_corenum_threshold = 0.4;" << std::endl;
  ss << std::endl;
  ss << "#include <cfloat>" << std::endl;
  ss << std::endl;

  return ss.str();
}

std::string TilingLib::PGOSearchFuncInputOutputCallBackDef(
    const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  int index = 0;
  for (auto input : fused_schedule_result.input_nodes) {
    ss << "void* input" << index++ << ", ";
  }
  index = 0;
  for (auto node : fused_schedule_result.output_nodes) {
    if (IsOps<Output>(node)) {
      ss << "void* output" << index++ << ", ";
    }
  }
  return ss.str();
}

std::string TilingLib::PGOSearchFuncInputOutputDef(const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  int index = 0;
  for (auto input : fused_schedule_result.input_nodes) {
    ss << "void* input" << index++ << " = nullptr, ";
  }
  index = 0;
  for (auto node : fused_schedule_result.output_nodes) {
    if (IsOps<Output>(node)) {
      ss << "void* output" << index++ << "= nullptr, ";
    }
  }
  return ss.str();
}

std::string TilingLib::PGOSearchFuncInputOutputCall(const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  int index = 0;
  for (auto input : fused_schedule_result.input_nodes) {
    ss << "input" << index++ << ", ";
  }
  index = 0;
  for (auto node : fused_schedule_result.output_nodes) {
    if (IsOps<Output>(node)) {
      ss << "output" << index++ << ", ";
    }
  }
  return ss.str();
}

std::string TilingLib::InferShapeDef(const ascir::HintGraph &graph) const {
  (void)graph;
  std::stringstream ss;

  ss << "namespace ge {" << std::endl;
  ss << "static ge::graphStatus InferShape(gert::InferShapeContext* context)" << std::endl;
  ss << "{" << std::endl;
  ss << "    return GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenCheckStaticShapeFunc(bool is_static) const {
  std::stringstream ss;
  ss << "extern \"C\" bool AutofuseIsStaticShape() {" << std::endl;
  ss << "  return " << (is_static ? "true" : "false") << ";" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

// 生成tiling缓存需要的接口
std::string TilingLib::GenTilingCacheFunc(const ascir::FusedScheduledResult &fused_schedule_result,
                                          const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string extern_c = "extern \"C\"";
  ss << extern_c << " ge::graphStatus GetSymbolTilingCacheKey(gert::TilingSymbolEvalContext *context)" << std::endl;
  ss << "{" << std::endl;
  ss << "  auto kernel_context = reinterpret_cast<gert::KernelContext *>(context);" << std::endl;
  ss << "  auto symbol_src_vec = kernel_context->GetOutputPointer<gert::TypedContinuousVector<int64_t>>(0U);"
     << std::endl;
  ss << "  if (symbol_src_vec == nullptr) {" << std::endl;
  ss << "    return ge::GRAPH_FAILED;" << std::endl;
  ss << "  }" << std::endl;
  ss << std::endl;

  uint32_t index = 0U;
  std::stringstream ss_tmp;

  for (const auto& vars : fused_schedule_result.origin_vars) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim 定义赋值和传参匹配
        ss_tmp << "  auto " << it->first << " = " << it->second << ";" << std::endl;
        ss_tmp << "  symbol_src_vec->MutableData()[" << std::to_string(index) << "] = " << it->first << ";"
               << std::endl;
        ss_tmp << std::endl;
        index++;
      }
    }
  }

  std::stringstream ss_size_chk;
  ss_size_chk << "  if (symbol_src_vec->GetCapacity() < " << std::to_string(index) << ") {" << std::endl;
  ss_size_chk << "    return ge::GRAPH_FAILED;" << std::endl;
  ss_size_chk << "  }" << std::endl;
  ss_size_chk << std::endl;
  ss << ((index != 0U) ? ss_size_chk.str() : "");

  ss << ss_tmp.str();
  ss << "  symbol_src_vec->SetSize(" << std::to_string(index) << ");" << std::endl;
  ss << "  return ge::GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenDfxInputSymbolInfo(const ascir::FusedScheduledResult& fused_schedule_result,
                                             const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  ss << R"(extern "C" ge::graphStatus DfxInputSymbolInfo(gert::TilingSymbolEvalContext *context, char *out_symbol_info, size_t size)
{
  if (out_symbol_info == nullptr || size == 0) {
    return ge::GRAPH_SUCCESS;
  }
  std::string symbol_info;)" << std::endl;

  bool first_sym = true;
  for (const auto& vars : fused_schedule_result.origin_vars) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        ss << "  auto " << it->first << " = " << it->second << ";" << std::endl;
        ss << "  symbol_info += (\"";
        if (first_sym) {
          first_sym = false;
        } else {
          ss << ", ";
        }
        ss  << it->first << ": \" + std::to_string(" << it->first << "));" << std::endl;
        ss << std::endl;
      }
    }
  }
  ss << R"(
  if (symbol_info.empty()) {
    out_symbol_info[0] = '\0';
    return ge::GRAPH_SUCCESS;
  }
  symbol_info += ".";
  if (strncpy_s(out_symbol_info, size, symbol_info.c_str(), std::min(symbol_info.size(), size - 1)) != 0) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
})" << std::endl;
  return ss.str();
}
}