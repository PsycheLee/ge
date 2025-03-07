#include "codegen.h"

#include <sstream>

#include "codegen_proto.h"
#include "codegen_kernel.h"
#include "codegen_tiling_data.h"
#include "tiling_key_stub.h"
#include "ascir_utils.h"
#include "ascgen_log.h"
#include "codegen_infershape.h"

using namespace codegen;

Codegen::Codegen(const CodegenOptions &options)
    : tiling_lib_(options.tiling_lib_path, options.tiling_lib_codegen_symbol) {}

Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const {
  // fot UT/ST shape info stub
  std::map<std::string, std::string> shape_info;
  return this->Generate(graph, shape_info, schedule_results, result);
}

Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info,
                                const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const {
  auto hint_graph = ascir::utils::DebugHintGraphStr(graph);
  LOG_PRINT("hint graph:\n%s", hint_graph.c_str());
  for (auto schedule_result : schedule_results) {
    for (auto schedule_group : schedule_result.schedule_groups) {
      for (auto impl : schedule_group.impl_graphs) {
        auto impl_graph = ascir::utils::DebugImplGraphStr(impl);
        LOG_PRINT("impl graph:\n%s", impl_graph.c_str());
      }
    }
  }
  result.proto = GenerateProto(graph);
  ASCCOMMON_CHK_STATUS_RET(GenerateKernel(graph, schedule_results, result.kernel), "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(graph, schedule_results);
  result.tiling = GenerateTiling(graph, schedule_results, shape_info);

  return ASCCOMMON_SUC;
}

Status Codegen::Generate(const ascir::HintGraph &graph,
                                const std::map<std::string, std::string> &shape_info,
                                const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const {
  auto hint_graph = ascir::utils::DebugHintGraphStr(graph);
  LOG_PRINT("hint graph:\n%s", hint_graph.c_str());
  for (auto schedule_result : schedule_results) {
    for (auto schedule_group : schedule_result.schedule_groups) {
      for (auto impl : schedule_group.impl_graphs) {
        auto impl_graph = ascir::utils::DebugImplGraphStr(impl);
        LOG_PRINT("impl graph:\n%s", impl_graph.c_str());
      }
    }
  }
  result.proto = GenerateProto(graph);
  ASCCOMMON_CHK_STATUS_RET(GenerateKernel(graph, schedule_results, result.kernel),
    "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(graph, schedule_results);
  result.tiling = GenerateTiling(graph, schedule_results, shape_info);

  return ASCCOMMON_SUC;
}

std::string Codegen::GenerateProto(const ascir::HintGraph &graph) const {
  OpProto op = OpProto::FromGraph(graph);
  nlohmann::json j = op;
  return j.dump();
}

std::string Codegen::GenerateTilingData(const ascir::HintGraph& hint_graph,
                                        const std::vector<ascir::ScheduleResult>& schedule_results) const {
  std::stringstream ss;
  ss << TilingData(hint_graph.GetName()).Generate(schedule_results);
  return ss.str();
}

std::string Codegen::GenerateTiling(const ascir::HintGraph &graph,
                                    const std::vector<ascir::ScheduleResult>& schedule_results,
                                    const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info) const {
  return this->tiling_lib_.Generate(graph, schedule_results, shape_info);
}

std::string Codegen::GenerateTiling(const ascir::HintGraph &graph,
                                    const std::vector<ascir::ScheduleResult>& schedule_results,
                                    const std::map<std::string, std::string> &shape_info) const {
  return this->tiling_lib_.Generate(graph, schedule_results, shape_info);
}

std::string Codegen::GenerateInferShape(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                        const std::map<std::string, string> &shape_info) const {
  InfershapeGen gen;
  return gen.GenInferShapeFunc(symbol_shape_str, shape_info);
}

Status Codegen::GenerateKernel(const ascir::HintGraph &graph,
                               const std::vector<ascir::ScheduleResult>& schedule_results, std::string &result) const {
  std::stringstream ss;

  ss << Kernel::IncludeAndDefines(graph.GetName());
  
  return Kernel::GenKernelFuncByTilingKey(graph, schedule_results, ss, result);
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
