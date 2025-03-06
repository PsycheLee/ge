#include "codegen.h"

#include <sstream>

#include "codegen_proto.h"
#include "codegen_kernel.h"
#include "codegen_tiling_data.h"
#include "tiling_key_stub.h"
#include "ascir_utils.h"
#include "ascgen_log.h"

using namespace codegen;

Codegen::Codegen(const CodegenOptions &options)
    : tiling_lib_(options.tiling_lib_path, options.tiling_lib_codegen_symbol) {}

Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::vector<ascir::ImplGraph>& impl_graphs, CodegenResult &result) const {
  // fot UT/ST shape info stub
  std::map<std::string, std::string> shape_info;
  return this->Generate(graph, shape_info, impl_graphs, result);
}
Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info,
                                const std::vector<ascir::ImplGraph> &impl_graphs, CodegenResult &result) const {
  auto hint_graph = ascir::utils::DebugHintGraphStr(graph);
  LOG_PRINT("hint graph:\n%s", hint_graph.c_str());
  for (auto impl : impl_graphs) {
    auto impl_graph = ascir::utils::DebugImplGraphStr(impl);
    LOG_PRINT("impl graph:\n%s", impl_graph.c_str());
  }
  result.proto = GenerateProto(graph);
  ASCCOMMON_CHK_STATUS_RET(GenerateKernel(graph, impl_graphs, result.kernel), "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(graph, impl_graphs);
  result.tiling = GenerateTiling(graph, impl_graphs, shape_info);

  return ASCCOMMON_SUC;
}

Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::map<std::string, std::string> &shape_info,
                                const std::vector<ascir::ImplGraph> &impl_graphs, CodegenResult &result) const {
  auto hint_graph = ascir::utils::DebugHintGraphStr(graph);
  LOG_PRINT("hint graph:\n%s", hint_graph.c_str());
  for (auto impl : impl_graphs) {
    auto impl_graph = ascir::utils::DebugImplGraphStr(impl);
    LOG_PRINT("impl graph:\n%s", impl_graph.c_str());
  }
  result.proto = GenerateProto(graph);
  ASCCOMMON_CHK_STATUS_RET(GenerateKernel(graph, impl_graphs, result.kernel), "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(graph, impl_graphs);
  result.tiling = GenerateTiling(graph, impl_graphs, shape_info);

  return ASCCOMMON_SUC;
}

std::string Codegen::GenerateProto(const ascir::HintGraph &graph) const {
  OpProto op = OpProto::FromGraph(graph);
  nlohmann::json j = op;
  return j.dump();
}

std::string Codegen::GenerateTilingData(const ascir::HintGraph& hint_graph,
                                        const std::vector<ascir::ImplGraph>& impl_graphs) const {
  std::stringstream ss;
  ss << TilingData(hint_graph.GetName()).Generate(impl_graphs);
  return ss.str();
}

std::string Codegen::GenerateTiling(const ascir::HintGraph &graph,
                                    const std::vector<ascir::ImplGraph> &impl_graphs,
                                    const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const {
  return this->tiling_lib_.Generate(graph, impl_graphs, shape_info);
}

std::string Codegen::GenerateTiling(const ascir::HintGraph &graph,
                                    const std::vector<ascir::ImplGraph> &impl_graphs,
                                    const std::map<std::string, std::string> &shape_info) const {
  return this->tiling_lib_.Generate(graph, impl_graphs, shape_info);
}

Status Codegen::GenerateKernel(const ascir::HintGraph &graph, const std::vector<ascir::ImplGraph>& impl_graphs, std::string &result) const {
  std::stringstream ss;

  ss << Kernel::IncludeAndDefines(graph.GetName());

  std::string tmp;
  for (uint32_t i = 0; i < impl_graphs.size(); i++) {
    ascir::ImplGraph kernel_graph(graph.GetName().c_str());
    kernel_graph.CopyFrom(impl_graphs[i]);
    Kernel kernel(kernel_graph.GetName());
    ASCCOMMON_CHK_STATUS_RET(Kernel::ParseGraph(kernel_graph, kernel), "Codegen parse graph failed");
    ASCCOMMON_CHK_STATUS_RET(kernel.Generate(impl_graphs[i].GetName(), tmp), "Codegen generate kernel for %s failed",
      impl_graphs[i].GetName().c_str());
    ss << tmp;
    if (i == (impl_graphs.size() - 1)) {
      ss << kernel.GenKernelFuncByTilingKey(impl_graphs);
    }
  }
  result = ss.str();
  return ASCCOMMON_SUC;
}

std::string Codegen::GenGetKernelAndJson(const std::string& kernel_path, const std::string& json_path) const {
  std::stringstream ss;
  std::ifstream kernel_file(kernel_path, std::ios::binary | std::ios::ate);
  if (!kernel_file.is_open()) {
    ERROR_PRINT("kernel_path::%s open failed", kernel_path.c_str());
    throw std::runtime_error("kernel_path::" + kernel_path + " open failed");
  }

  std::streamsize kernel_file_size = kernel_file.tellg();
  kernel_file.seekg(0, std::ios::beg);
  std::vector<uint8_t> kernel_data(kernel_file_size);
  kernel_file.read(reinterpret_cast<char*>(kernel_data.data()), kernel_file_size);
  kernel_file.close();

  std::ifstream json_file(json_path, std::ios::binary | std::ios::ate);
  if (!json_file.is_open()) {
    ERROR_PRINT("json_path::%s open failed", json_path.c_str());
    throw std::runtime_error("json_path::" + json_path + " open failed");
  }

  std::streamsize json_file_size = json_file.tellg();
  json_file.seekg(0, std::ios::beg);
  std::vector<uint8_t> json_data(json_file_size);
  json_file.read(reinterpret_cast<char*>(json_data.data()), json_file_size);
  json_file.close();

  ss << "#include <cstdint>" << std::endl;
  ss << "#include <vector>" << std::endl;
  ss << "void GetKernelAndJson(uint8_t* kernel, uint32_t& kernel_len, uint8_t* json, uint32_t& json_len) {" << std::endl;
  ss << "  std::vector<uint8_t> temp_kernel = {";
  for (uint32_t i = 0; i < kernel_file_size; i++) {
    if (i % 20 == 0) {
      ss << std::endl << "    ";
    }
    ss << std::to_string(kernel_data[i]) << ", ";
  }
  ss << "};" << std::endl;
  ss << "  for (uint32_t i = 0; i < " << std::to_string(kernel_file_size) << "; i++) {" << std::endl;
  ss << "    kernel[i] = temp_kernel[i];" << std::endl;
  ss << "  }" << std::endl;
  ss << "  kernel_len = " << std::to_string(kernel_file_size) << ";" << std::endl;

  ss << "  std::vector<uint8_t> temp_json = {";
  for (uint32_t i = 0; i < json_file_size; i++) {
    if (i % 20 == 0) {
      ss << std::endl << "    ";
    }
    ss << std::to_string(json_data[i]) << ", ";
  }
  ss << "};" << std::endl;
  ss << "  for (uint32_t i = 0; i < " << std::to_string(json_file_size) << "; i++) {" << std::endl;
  ss << "    kernel[i] = temp_json[i];" << std::endl;
  ss << "  }" << std::endl;
  ss << "  json_len = " << std::to_string(json_file_size) << ";" << std::endl;
  ss << "}";
  return ss.str();
}
