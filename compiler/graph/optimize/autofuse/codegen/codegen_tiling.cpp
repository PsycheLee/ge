#include "codegen_tiling.h"

#include "dlfcn.h"
#include <sstream>
#include "codegen_common.h"
#include "ascir_ops.h"
// #include "gen_tiling_impl.h"
#include "ascir_ops_utils.h"
#include "ascgen_log.h"

using namespace ge::ascir_op;
using namespace ascir;
using namespace codegen;
using namespace ge::ops;

TilingLib::TilingLib(const std::string &lib_path, const std::string &codegen_symbol_name) {
  LOG_PRINT("TilingLib lib_path:%s, symbol_name:%s", lib_path.c_str(), codegen_symbol_name.c_str());
  if (lib_path.empty() || codegen_symbol_name.empty()) {
    // this->codegen_func_ = att::GenTilingImplAutoFuse;
    return;
  }

  this->codegen_func_ = nullptr;
  auto handle = dlopen(lib_path.c_str(), RTLD_LAZY);
  if (!handle) {
      ERROR_PRINT("TilingLib lib dlopen fail lib_path:%s", lib_path.c_str());
      std::cerr << "TilingLib open from " << lib_path << " failed. " << dlerror() << std::endl;
      return;
  }

  auto func = dlsym(handle, codegen_symbol_name.c_str());
  if (!func) {
    ERROR_PRINT("TilingLib function dlsym fail symbol_name:%s", codegen_symbol_name.c_str());
    dlclose(handle);
    std::cerr << "Get codegen function from " << codegen_symbol_name << " failed. " << dlerror() << std::endl;
    return;
  }

  this->codegen_func_ = reinterpret_cast<TilingLibCodegenFunc>(func);
}

std::string TilingLib::Generate(const HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                                const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const {
  std::stringstream ss;
  std::string graph_name = CamelToLowerSneak(graph.GetName());

  ss << "#include <stdexcept>" << std::endl;
  ss << "#include \"" << graph_name << "_tiling_data.h\"" << std::endl;
  ss << "#ifndef __CCE_KT_TEST__" << std::endl;
  ss << "#include \"register/op_def_registry.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/infer_shape_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/kernel_context.h\"" << std::endl;
  ss << "#endif" << std::endl;
  ss << std::endl;

  if (this->codegen_func_ != nullptr) {
    std::map<std::string, std::string> options;
    std::string tiling_func;
    std::string tiling_name = graph.GetName() + "TilingData";
    options.emplace("tiling_data_type_name", tiling_name);
    options.emplace("solver_type", "HighPerf");
    if (!this->codegen_func_(graph_name, schedule_results, options, tiling_func)) {
      ERROR_PRINT("Codegen Gen tiling func failed, graph:%s", graph_name.c_str());
      throw std::runtime_error("Gen tiling func failed, graph:" + graph_name);
    }

    ss << tiling_func;
  } else {
    LOG_PRINT("TilingLib generate stub GetTiling func start");
    ss << "namespace optiling {" << std::endl;
    ss << "extern \"C\" bool GetTiling(" << graph.GetName().c_str() << "TilingData& tiling_data, int32_t tilingCaseId=-1) {" << std::endl;
    ss << "  return true;" << std::endl;
    ss << "}" << std::endl;
    ss << "}" << std::endl;
  }
  ss << std::endl;

  ss << "#ifndef __CCE_KT_TEST__" << std::endl;

  ss << TilingFuncDef(graph, shape_info);
  ss << std::endl;

  ss << ExternFunctionDeclare(graph) << std::endl;
/*
  ss << InferShapeDef(graph);
  ss << std::endl;

  ss << OpDef(graph);
  ss << std::endl;
*/
  ss << "#endif" << std::endl;

  return ss.str();
}

std::string TilingLib::Generate(const HintGraph &graph, const std::vector<ascir::ScheduleResult>& schedule_results,
                                const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string graph_name = CamelToLowerSneak(graph.GetName());

  ss << "#include <stdexcept>" << std::endl;
  ss << "#include \"" << graph_name << "_tiling_data.h\"" << std::endl;
  ss << "#ifndef __CCE_KT_TEST__" << std::endl;
  ss << "#include \"register/op_def_registry.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/infer_shape_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/kernel_context.h\"" << std::endl;
  ss << "#endif" << std::endl;
  ss << std::endl;

  if (this->codegen_func_ != nullptr) {
    std::map<std::string, std::string> options;
    std::string tiling_func;
    std::string tiling_name = graph.GetName() + "TilingData";
    options.emplace("tiling_data_type_name", tiling_name);
    options.emplace("solver_type", "HighPerf");
    if (!this->codegen_func_(graph_name, schedule_results, options, tiling_func)) {
      ERROR_PRINT("Codegen Gen tiling func failed, graph:%s", graph_name.c_str());
      throw std::runtime_error("Gen tiling func failed, graph:" + graph_name);
    }

    ss << tiling_func;
  } else {
    LOG_PRINT("TilingLib generate stub GetTiling func start");
    ss << "namespace optiling {" << std::endl;
    ss << "extern \"C\" bool GetTiling(" << graph.GetName().c_str() << "TilingData& tiling_data, int32_t tilingCaseId=-1) {" << std::endl;
    ss << "  return true;" << std::endl;
    ss << "}" << std::endl;
    ss << "}" << std::endl;
  }
  ss << std::endl;

  ss << "#ifndef __CCE_KT_TEST__" << std::endl;

  ss << TilingFuncDef(graph, shape_info);
  ss << std::endl;

  ss << ExternFunctionDeclare(graph) << std::endl;
/*
  ss << InferShapeDef(graph);
  ss << std::endl;

  ss << OpDef(graph);
  ss << std::endl;
*/
  ss << "#endif" << std::endl;

  return ss.str();
}

std::string TilingLib::TilingFuncDef(const HintGraph &graph,
                                     const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const {
  std::stringstream ss;
  std::string tiling_func_name = graph.GetName() + "TilingFunc";
  std::string tiling_data_name = graph.GetName() + "TilingData";

  ss << this->GenGetTilingSizeFunc(graph, tiling_data_name) << std::endl;
  ss << this->GenTilingFunc(graph, tiling_func_name, tiling_data_name) << std::endl;
  ss << this->GenExternTilingFunc(graph, shape_info, tiling_func_name, tiling_data_name) << std::endl;

  return ss.str();
}

std::string TilingLib::TilingFuncDef(const HintGraph &graph,
                                     const std::map<std::string, std::string> &shape_info) const {
  std::stringstream ss;
  std::string tiling_func_name = graph.GetName() + "TilingFunc";
  std::string tiling_data_name = graph.GetName() + "TilingData";

  ss << this->GenTilingFunc(graph, tiling_func_name, tiling_data_name) << std::endl;
  ss << this->GenExternTilingFunc(graph, shape_info, tiling_func_name, tiling_data_name) << std::endl;

  return ss.str();
}

std::string TilingLib::GenTilingFunc(const HintGraph &graph, const std::string func, const std::string tiling) const {
  std::stringstream ss;

  ss << "extern \"C\" ge::graphStatus " << func << "(";
  int index = 0;
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      ss << "uint32_t s" << index++ << ", ";
    }
  }
  ss << tiling <<"* tiling, uint32_t* workspaceSize, uint64_t *blockDim)" << std::endl;
  ss << "{" << std::endl;

  // Use first input shape pass all size variable value
  // ss << "  const gert::Shape& size_var_shape = context->GetInputShape(0)->GetOriginShape();" << std::endl;
  ss << "  tiling->set_block_dim(48);" << std::endl; // Only consider 48 for now

  index = 0;
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      ss << "  tiling->set_" << var_define << "(s" << index++ << ");" << std::endl;
    }
  }
  ss << std::endl;

  ss << "  tiling->set_ub_size(184*1024);" << std::endl; // TODO: SE确认传递硬件字段
  ss << "  if (!optiling::GetTiling(*tiling, -1)) {return ge::GRAPH_FAILED;}" << std::endl;
  ss << "  *blockDim = tiling->get_block_dim();" << std::endl; // Only consider 48 for now
  ss << "  *workspaceSize = 32 * 1024;" << std::endl;
  ss << std::endl;

  ss << "  return ge::GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenExternTilingFunc(const HintGraph &graph,
                                           const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info,
                                           const std::string func, const std::string tiling) const {
  std::stringstream ss;
  std::string extern_c = "extern \"C\"";
  uint32_t index = 0;
  // static shape extern api
  ss << extern_c << " ge::graphStatus " << CamelToLowerSneak(func) << "_v2"
     << "(uint32_t* s, void* tiling, uint32_t* workspaceSize, uint64_t *blockDim)" << std::endl;
  ss << "{" <<std::endl;
  ss << "  return " << func << "(";
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      ss << "s[" << index++ << "], ";
    }
  }
  ss << "(" << tiling << "*)tiling, workspaceSize, blockDim);" << std::endl;
  ss << "}" << std::endl;

  // dynamic shape extern api
  if (shape_info.empty()) {
    LOG_PRINT("TilingLib shape_info is empty, skip dynamic tiling function generation");
    return ss.str();
  }
  ss << extern_c << " ge::graphStatus " << CamelToLowerSneak(func) << "_v3"
     << "(gert::GetInputFromGraphDataContext *context)" << std::endl;
  ss << "{" << std::endl;
  ss << "  gert::KernelContext *kernel_context =  (gert::KernelContext *)context;" << std::endl;
  ss << "  auto tiling_data = kernel_context->GetOutputPointer<void *>(0);" << std::endl;
  ss << "  auto workspace_size = kernel_context->GetOutputPointer<uint32_t>(1);" << std::endl;
  ss << "  auto block_dim = kernel_context->GetOutputPointer<uint64_t>(2);" << std::endl;
  ss << "  if (tiling_data == nullptr)" << std::endl;
  ss << "  {" << std::endl;
  ss << "    return ge::FAILED;" << std::endl;
  ss << "  }" << std::endl;
  index = 0;
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      auto it = shape_info.find(var_define);
      if (it == shape_info.end()) {
        continue;
      }
      ss << "  auto s" << index++ << " = context->GetDimValueFromGraphInputData("
         << it->second.first << ", " << it->second.second << ");" << std::endl;
    }
  }
  ss << "  return " << func << "(";
  for (uint32_t i = 0; i < index; i++) {
    ss << "s" << i <<", ";
  }
  ss << "(" << tiling << " *)(*tiling_data), workspace_size, block_dim);" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenExternTilingFunc(const HintGraph &graph,
                                           const std::map<std::string, std::string> &shape_info,
                                           const std::string func, const std::string tiling) const {
  std::stringstream ss;
  std::string extern_c = "extern \"C\"";
  std::string tiling_context = R"(
namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      int64_t GetDimValueFromGraphInputData(const int64_t index, const int64_t dim_index) {
        auto *shape = GetInputPointer<Shape>(index);
        if (shape == nullptr) {
          return Shape::kInvalidDimValue;
        }
        return shape->GetDim(dim_index);
      }
  };
})";
  uint32_t index = 0;
  ss << tiling_context << std::endl;
  ss << extern_c << " ge::graphStatus " << CamelToLowerSneak(func) << "_v2"
     << "(gert::TilingSymbolEvalContext *context)" << std::endl;
  ss << "{" << std::endl;
  for (auto sizeptr : graph.GetAllSizeVar()) {
    if (!(sizeptr->expr.IsConstExpr())) {
      std::string var_define = std::string(sizeptr->expr.Str().get());
      auto it = shape_info.find(var_define);
      if (it == shape_info.end()) {
        continue;
      }
      ss << "  auto s" << index++ << " = context->" << it->second << std::endl;
    }
  }
  ss << "  auto kernel_context =  reinterpret_cast<gert::KernelContext *>(context);" << std::endl;
  ss << "  uint32_t workspace_size;" << std::endl;
  ss << "  uint64_t block_dim;" << std::endl;
  ss << "  auto tiling_data_ptr = kernel_context->GetOutputPointer<gert::TilingData *>(gert::TilingContext::kOutputTilingData);" << std::endl;
  ss << "  if (tiling_data_ptr == nullptr) {return ge::FAILED;}" << std::endl;
  ss << "  auto tiling_data_holder = gert::TilingData::CreateCap(sizeof(" << tiling << "));" << std::endl;
  ss << "  *tiling_data_ptr = reinterpret_cast<gert::TilingData *>(tiling_data_holder.get());" << std::endl;
  ss << "  auto ret = " << func << "(";
  for (uint32_t i = 0; i < index; i++) {
    ss << "s" << i <<", ";
  }
  ss << "reinterpret_cast<" << tiling << " *>(tiling_data_holder.get()), &workspace_size, &block_dim);" << std::endl;
  ss << "  context->SetBlockDim(block_dim);" << std::endl;
  ss << "  *context->GetWorkspaceSizes(0) = workspace_size;" << std::endl;
  ss << "  return ret;" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::GenGetTilingSizeFunc(const ascir::HintGraph &graph,const std::string tiling) const {
  std::stringstream ss;
  std::string tiling_func_name = graph.GetName() + "GetTilingSize";
  ss << "extern \"C\" size_t " << CamelToLowerSneak(tiling_func_name) << "()" << std::endl;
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
  //ss << extern_c << " uint32_t launch_and_profiling_" << graph_name
  //   << "(uint32_t blockDim, void* stream, void **args, uint32_t size);" << std::endl;
  //ss << std::endl;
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
  std::stringstream ss;

  ss << "namespace ge {" << std::endl;
  ss << "static ge::graphStatus InferShape(gert::InferShapeContext* context)" << std::endl;
  ss << "{" << std::endl;
  ss << "    return GRAPH_SUCCESS;" << std::endl;
  ss << "}" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string TilingLib::OpDef(const HintGraph &graph) const {
  std::stringstream ss;

  ss << "namespace ops {" << std::endl;
  ss << "class " << graph.GetName() << " : public OpDef {" << std::endl;
  ss << "public:" << std::endl;
  ss << "    explicit " << graph.GetName() << "(const char* name) : OpDef(name)" << std::endl;
  ss << "    {" << std::endl;

  for (auto input : graph.GetInputNodes()) {
    ss << OpInputDef(input);
  }
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Output>(node)) {
      ss << OpOutputDef(node);
    }
  }
  ss << std::endl;

  ss << "        this->SetInferShape(ge::InferShape);" << std::endl;
  ss << "        this->AICore().SetTiling(optiling::TilingFunc);" << std::endl;
  ss << "        this->AICore().AddConfig(\"ascend910b\");" << std::endl;
  ss << "    }" << std::endl;
  ss << "};" << std::endl;
  ss << std::endl;

  ss << "OP_ADD(" << graph.GetName() << ");" << std::endl;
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
    ERROR_PRINT("Codegen unsupported dtype:%d", dtype);
    throw std::runtime_error("Unsupported dtype " + std::to_string(dtype));
  }

  return it->second;
}

std::string TilingLib::OpInputDef(const NodeView &node) const {
  std::stringstream ss;

  ss << "        this->Input(\"" << node->GetName() << "\")" << std::endl;
  ss << "            .ParamType(REQUIRED)" << std::endl;
  ss << "            .DataType({" << GeDtypeName(node->outputs[0].attr.dtype) << "})" << std::endl;
  ss << "            .Format({ge::FORMAT_ND})" << std::endl;
  ss << "            .UnknownShapeFormat({ge::FORMAT_ND});" << std::endl;

  return ss.str();
}

std::string TilingLib::OpOutputDef(const NodeView &node) const {
  std::stringstream ss;

  ss << "        this->Output(\"" << node->GetName() << "\")" << std::endl;
  ss << "            .ParamType(REQUIRED)" << std::endl;
  ss << "            .DataType({" << GeDtypeName(node->inputs[0].attr.dtype) << "})" << std::endl;
  ss << "            .Format({ge::FORMAT_ND})" << std::endl;
  ss << "            .UnknownShapeFormat({ge::FORMAT_ND});" << std::endl;

  return ss.str();
}
