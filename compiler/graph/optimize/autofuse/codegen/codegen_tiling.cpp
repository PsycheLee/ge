#include "codegen_tiling.h"
#include "dlfcn.h"
#include "common_utils.h"
#include "ascir_ops.h"
#include "gen_tiling_impl.h"
#include "ascir_ops_utils.h"
#include "common/ge_common/debug/log.h"

using namespace ge::ascir_op;
using namespace ascir;
using namespace codegen;
using namespace ge::ops;
using namespace ascgen_utils;

TilingLib::TilingLib(const std::string &lib_path, const std::string &codegen_symbol_name) {
  GELOGI("TilingLib lib_path:%s, symbol_name:%s", lib_path.c_str(), codegen_symbol_name.c_str());
  if (lib_path.empty() || codegen_symbol_name.empty()) {
    GELOGI("TilingLib using default att api: GenTilingImplAutoFuseV2");
    this->codegen_func_ = att::GenTilingImplAutoFuseV2;
    return;
  }

  this->codegen_func_ = nullptr;
  auto handle = dlopen(lib_path.c_str(), RTLD_LAZY);
  if (!handle) {
      GELOGE(ge::FAILED, "TilingLib lib dlopen fail lib_path:%s", lib_path.c_str());
      return;
  }

  auto func = dlsym(handle, codegen_symbol_name.c_str());
  if (!func) {
    GELOGE(ge::FAILED, "TilingLib function dlsym fail symbol_name:%s", codegen_symbol_name.c_str());
    dlclose(handle);
    return;
  }

  this->codegen_func_ = reinterpret_cast<TilingLibCodegenFunc>(func);
}

std::string TilingLib::Generate(const HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                                const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string graph_name = GenValidName(graph.GetName());

  ss << "#include <stdexcept>" << std::endl;
  ss << "#include \"" << CamelToLowerSneak(graph_name) << "_tiling_data.h\"" << std::endl;
  ss << "#ifndef __CCE_KT_TEST__" << std::endl;
  ss << "#include \"register/op_def_registry.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/infer_shape_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/kernel_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/continuous_vector.h\"" << std::endl;
  ss << "#include \"platform/platform/platform_infos_def.h\"" << std::endl;
  ss << "#include \"platform_ascendc.h\"" << std::endl;
 
  ss << "#endif" << std::endl;
  ss << std::endl;

  if (this->codegen_func_ != nullptr) {
    std::map<std::string, std::string> options;
    std::string tiling_func;
    std::string tiling_name = graph_name + "TilingData";
    options.emplace("tiling_data_type_name", tiling_name);
    options.emplace("solver_type", "AxesReorder");
    if (!this->codegen_func_(graph.GetName(), schedule_results, options, tiling_func)) {
      GELOGE(ge::FAILED, "Codegen Gen tiling func failed, graph:%s", graph_name.c_str());
      throw std::runtime_error("Gen tiling func failed, graph:" + graph_name);
    }

    ss << tiling_func;
  } else {
    GELOGI("TilingLib generate stub GetTiling func start");
    ss << "namespace optiling {" << std::endl;
    ss << "extern \"C\" bool GetTiling(" << graph_name.c_str() << "TilingData& tiling_data, int32_t tilingCaseId=-1) {" << std::endl;
    ss << "  return true;" << std::endl;
    ss << "}" << std::endl;
    ss << "}" << std::endl;
  }
  ss << std::endl;

  ss << "#ifndef __CCE_KT_TEST__" << std::endl;

  ss << TilingFuncDef(graph, schedule_results, shape_info);
  ss << std::endl;
  ss << "#endif" << std::endl;

  return ss.str();
}

std::string TilingLib::TilingFuncDef(const HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results, 
                                     const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string graph_name = ascgen_utils::GenValidName(graph.GetName());
  std::string tiling_func_name = graph_name + "TilingFunc";
  std::string tiling_data_name = graph_name + "TilingData";

  ss << this->GenGetTilingSizeFunc(graph, tiling_data_name) << std::endl;
  ss << this->GenTilingFunc(graph, shape_info, schedule_results, tiling_func_name, tiling_data_name) << std::endl;
  ss << this->GenExternTilingFunc(graph, shape_info, tiling_func_name, tiling_data_name) << std::endl;
  ss << this->GenTilingCacheFunc(graph, shape_info);

  return ss.str();
}

void TilingLib::TilingProcessSymbolToTiling(const ascir::ImplGraph &graph, size_t res_num, size_t group_num,
                                            std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const {
  for (auto size : graph.GetAllSizeVar()) {
    if (size->expr.IsConstExpr()) {
      continue;
    }
    std::string ori_sym = size->expr.ToString();
    std::string tiling_var = "tiling->schedule_result" + std::to_string(res_num) +
                             "_g" + std::to_string(group_num) + "_tiling_data";
                             ori_sym_tiling_map[ori_sym] = tiling_var;
    GELOGD("TilingProcessSymbolToTiling make tiling var set [%s:%s]", ori_sym.c_str(), tiling_var.c_str());
  }
}

void TilingLib::TilingMappingSymbolToTiling(const std::vector<ascir::ScheduleResult>& schedule_results,
                                            std::unordered_map<std::string, std::string> &ori_sym_tiling_map) const {
  if ((schedule_results.size() == 0) || ((schedule_results.size() == 1) && (schedule_results[0].schedule_groups.size() == 1))) {
    ori_sym_tiling_map.clear();
  } else {
    for (size_t i = 0; i < schedule_results.size(); i++) {
      for (size_t j = 0; j < schedule_results[i].schedule_groups.size(); j++) {
        for (auto graph : schedule_results[i].schedule_groups[j].impl_graphs) {
          TilingProcessSymbolToTiling(graph, i, j, ori_sym_tiling_map);
        }
      }
    }
  }
}

std::string TilingLib::TilingGenWorkspaceSize(const std::vector<ascir::ScheduleResult>& schedule_results) const {
  ge::Expression ws_size = ge::Symbol(0);
  if (!schedule_results.empty()) {
    ws_size = ascgen_utils::CalculateWorkspaceSize(schedule_results[0].workspace_nodes);
  }
  GELOGI("TilingGenWorkspaceSize generate workspace size is %s", ws_size.ToString().c_str());
  std::unordered_map<std::string, std::string> ori_sym_tiling_map;
  TilingMappingSymbolToTiling(schedule_results, ori_sym_tiling_map);
  std::vector<std::pair<ge::Expression, ge::Expression>> sizes;
  std::vector<ge::Expression> ori_symbols = ws_size.FreeSymbols();
  for (auto &ori : ori_symbols) {
    if (!(ori.IsConstExpr())) {
      std::string tiling_var;
      if (ori_sym_tiling_map.empty()) {
        tiling_var = "tiling->" + ori.ToString();
      } else {
        tiling_var = ori_sym_tiling_map.at(ori.ToString()) + "." + ori.ToString();
      }
      ge::Expression tiling_sizevar = ge::Symbol(tiling_var.c_str());
      GELOGD("TilingGenWorkspaceSize make tiling var set [%s:%s]", ori.ToString().c_str(), tiling_var.c_str());
      sizes.emplace_back(std::make_pair(ori, tiling_sizevar));
    }
  }
  std::string ws_size_str = ws_size.Replace(sizes).ToString();
  return ws_size_str;
}

void TilingLib::TilingSetShapeDim(std::stringstream& tiling_set_shape_dim,const std::string& var_define, 
                                  const std::vector<ascir::ScheduleResult>& schedule_results) const {
  if ((schedule_results.size() == 0) || ((schedule_results.size() == 1) && (schedule_results[0].schedule_groups.size() == 1))) {
    tiling_set_shape_dim << "  tiling->set_" << var_define << "(" << var_define << ");" << std::endl;
  } else {
    for (size_t i = 0; i < schedule_results.size(); i++) {
      for (size_t j = 0; j < schedule_results[i].schedule_groups.size(); j++) {
        tiling_set_shape_dim << "  tiling->schedule_result" << i << "_g" << j << "_tiling_data" << ".set_" 
                             << var_define << "(" << var_define << ");" << std::endl;
      }
    }
  }
}

std::string TilingLib::GenTilingFunc(const HintGraph &graph, const std::map<std::string, std::string> &shape_info,
                                     const std::vector<ascir::ScheduleResult>& schedule_results, const std::string func,
                                     const std::string tiling) const {
  std::stringstream ss;
  std::stringstream shape_dim_def;
  std::stringstream tiling_set_shape_dim;

  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim参数和tiling set shape dim匹配
        shape_dim_def << "uint32_t " << var_define << ", ";
        TilingSetShapeDim(tiling_set_shape_dim, var_define, schedule_results);
      }
    }
  }
  ss << "extern \"C\" ge::graphStatus " << func << "(";
  ss << shape_dim_def.str();
  ss << tiling <<"* tiling, uint32_t* workspaceSize, uint64_t *blockDim,";
  ss << " uint32_t aiv_num, uint32_t ub_size)" << std::endl;
  ss << "{" << std::endl;

  // Use first input shape pass all size variable value
  ss << tiling_set_shape_dim.str();
  ss << "  tiling->set_block_dim(aiv_num);" << std::endl;
  ss << "  tiling->set_ub_size(ub_size);" << std::endl;
  ss << "  if (!optiling::GetTiling(*tiling, -1)) {return ge::GRAPH_FAILED;}" << std::endl;
  ss << "  *blockDim = tiling->get_block_dim();" << std::endl; // Only consider 48 for now
  ss << "  *workspaceSize = " << TilingGenWorkspaceSize(schedule_results) << ";" << std::endl;
  ss << std::endl;

  ss << "  return ge::GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenExternTilingFunc(const HintGraph &graph,
                                           const std::map<std::string, std::string> &shape_info,
                                           const std::string func, const std::string tiling) const {
  std::stringstream ss;
  std::stringstream shape_dim_def;
  std::stringstream shape_dim_param;
  std::string extern_c = "extern \"C\"";
  std::string tiling_context = R"(
namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
        auto *tensor = GetInputPointer<gert::Tensor>(data_index);
        if (tensor == nullptr) {
          return nullptr;
        }
        return tensor;
      }
  };
})";

  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim 定义赋值和传参匹配
        shape_dim_def << "  auto " << it->first << " = " << it->second << ";" << std::endl;
        shape_dim_param << it->first << ", ";
      }
    }
  }
  ss << tiling_context << std::endl;
  ss << extern_c << " ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)" << std::endl;
  ss << "{" << std::endl;

  ss << "  auto extend_context = reinterpret_cast<const gert::KernelContext *>(context);" << std::endl;
  ss << "  auto input_size = extend_context->GetInputNum();" << std::endl;
  ss << "  auto platform = extend_context->GetInputValue<fe::PlatFormInfos *>(input_size - 1);" << std::endl;
  ss << "  auto ascendc_platform = platform_ascendc::PlatformAscendC(platform);" << std::endl;
  ss << "  static bool not_init = true;" << std::endl;
  ss << "  static uint32_t aiv_num = 0;" << std::endl;
  ss << "  static uint64_t ub_size = (184 * 1024);" << std::endl;
  ss << "  if (not_init) {" << std::endl;
  ss << "    not_init = false;" << std::endl;
  ss << "    aiv_num = ascendc_platform.GetCoreNumAiv();" << std::endl;
  ss << "    ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);" << std::endl;
  ss << "  }" << std::endl;
  ss << shape_dim_def.str();
  ss << "  auto tiling_data =  context->GetTilingData<" << tiling << ">();" << std::endl;
  ss << "  uint32_t workspace_size;" << std::endl;
  ss << "  uint64_t block_dim;" << std::endl;
  ss << "  auto ret = " << func << "(";
  ss << shape_dim_param.str();
  ss << "tiling_data, &workspace_size, &block_dim, aiv_num, (uint32_t)ub_size);" << std::endl;
  ss << "  context->SetBlockDim(block_dim);" << std::endl;
  ss << "  *context->GetWorkspaceSizes(1) = workspace_size;" << std::endl;
  ss << "  return ret;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenGetTilingSizeFunc(const ascir::HintGraph &graph,const std::string tiling) const {
  std::stringstream ss;
  GELOGI("start %s Gen GetTilingDataSize function", graph.GetName().c_str());
  ss << "extern \"C\" size_t GetTilingDataSize()" << std::endl;
  ss << "{" <<std::endl;
  ss << "  return sizeof(" << tiling << ");" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::ExternFunctionDeclare(const ascir::HintGraph &graph) const {
  std::string graph_name = CamelToLowerSneak(graph.GetName());
  std::string tiling_data_name = graph.GetName() + "TilingData";
  std::string extern_c = "extern \"C\"";
  std::stringstream ss;

  ss << extern_c << " uint32_t aclrtlaunch_" << graph_name << "(...);" << std::endl;
  ss << "void init_" << graph_name << "(void)" << std::endl;
  ss << "{  aclrtlaunch_" << graph_name << "(0);  }" << std::endl;
  // 此处Ascend框架适配后放开
  ss << extern_c << " uint32_t ascgen_launch_" << graph_name
     << "(uint32_t blockDim, void* stream, void** input_data, int32_t input_num, void** output_data, int32_t output_num, void* workspace, void* tiling_data)" << std::endl;
  ss << "{" << std::endl;
  ss << "  return aclrtlaunch_" << graph_name << "(blockDim, stream, ";
  int index = 0;
  for (auto input : graph.GetInputNodes()) {
    ss << "input_data[" << index++ << "], ";
  }
  index = 0;
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Output>(node)) {
      ss << "output_data[" << index++ << "], ";
    }
  }
  ss << "workspace, ";
  ss << "(" << tiling_data_name << "*)tiling_data);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}


std::string TilingLib::InferShapeDef(const HintGraph &graph) const {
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

// 生成tiling缓存需要的接口
std::string TilingLib::GenTilingCacheFunc(const HintGraph &graph,
  const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string extern_c = "extern \"C\"";
  ss << extern_c << " ge::graphStatus GetSymbolTilingCacheKey(gert::TilingSymbolEvalContext *context)" << std::endl;
  ss << "{" << std::endl;
  ss << "  auto kernel_context = reinterpret_cast<gert::KernelContext *>(context);" << std::endl;
  ss << "  auto symbol_src_vec = kernel_context->GetOutputPointer<gert::TypedContinuousVector<int64_t>>(0U);" << std::endl;
  ss << "  if (symbol_src_vec == nullptr) {" << std::endl;
  ss << "    return ge::GRAPH_FAILED;" <<  std::endl;
  ss << "  }" << std::endl;
  ss << std::endl;

  uint32_t index = 0U;
  std::stringstream ss_tmp;
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        // shape dim 定义赋值和传参匹配
        ss_tmp << "  auto " << it->first << " = " << it->second << ";" << std::endl;
        ss_tmp << "  symbol_src_vec->MutableData()[" << std::to_string(index) <<"] = " << it->first << ";" << std::endl;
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

static const std::string GeDtypeName(ge::DataType dtype) {
  const std::map<ge::DataType, std::string> dtype_map = {
    {ge::DT_FLOAT, "ge::DT_FLOAT"},
    {ge::DT_FLOAT16, "ge::DT_FLOAT16"},
    {ge::DT_INT8, "ge::DT_INT8"},
    {ge::DT_INT32, "ge::DT_INT32"},
    {ge::DT_UINT8, "ge::DT_UINT8"},
    {ge::DT_INT16, "ge::DT_INT16"},
    {ge::DT_UINT16, "ge::DT_UINT16"},
    {ge::DT_UINT32, "ge::DT_UINT32"},
    {ge::DT_INT64, "ge::DT_INT64"},
    {ge::DT_UINT64, "ge::DT_UINT64"},
    {ge::DT_DOUBLE, "ge::DT_DOUBLE"},
    {ge::DT_BOOL, "ge::DT_BOOL"},
    {ge::DT_STRING, "ge::DT_STRING"},
    {ge::DT_DUAL_SUB_INT8, "ge::DT_DUAL_SUB_INT8"},
    {ge::DT_DUAL_SUB_UINT8, "ge::DT_DUAL_SUB_UINT8"},
    {ge::DT_COMPLEX64, "ge::DT_COMPLEX64"},
    {ge::DT_COMPLEX128, "ge::DT_COMPLEX128"},
    {ge::DT_QINT8, "ge::DT_QINT8"},
    {ge::DT_QINT16, "ge::DT_QINT16"},
    {ge::DT_QINT32, "ge::DT_QINT32"},
    {ge::DT_QUINT8, "ge::DT_QUINT8"},
    {ge::DT_QUINT16, "ge::DT_QUINT16"},
    {ge::DT_RESOURCE, "ge::DT_RESOURCE"},
    {ge::DT_STRING_REF, "ge::DT_STRING_REF"},
    {ge::DT_DUAL, "ge::DT_DUAL"},
    {ge::DT_VARIANT, "ge::DT_VARIANT"},
    {ge::DT_BF16, "ge::DT_BF16"},
    {ge::DT_UNDEFINED, "ge::DT_UNDEFINED"},
    {ge::DT_INT4, "ge::DT_INT4"},
    {ge::DT_UINT1, "ge::DT_UINT1"},
    {ge::DT_INT2, "ge::DT_INT2"},
    {ge::DT_UINT2, "ge::DT_UINT2"},
    {ge::DT_COMPLEX32, "ge::DT_COMPLEX32"},
  };

  auto it = dtype_map.find(dtype);
  if (it == dtype_map.end()) {
    GELOGE(ge::FAILED, "Codegen unsupported dtype:%d", dtype);
    throw std::runtime_error("Unsupported dtype " + std::to_string(dtype));
  }

  return it->second;
}
