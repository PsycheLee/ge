#include "codegen.h"

#include <sstream>

#include "codegen_proto.h"
#include "codegen_kernel.h"
#include "codegen_tiling_data.h"
#include "tiling_key_stub.h"
#include "ascir_utils.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "codegen_infershape.h"

using namespace codegen;

namespace {
constexpr uint32_t ELEMENTS_PER_LINE = 20;
constexpr size_t kMaxUnfoldedIoNum = 64U;
constexpr size_t kKernelMaxIoNum = 190U;
}  // namespace
Codegen::Codegen(const CodegenOptions &options)
    : tiling_lib_(options.tiling_lib_path, options.tiling_lib_codegen_symbol) {}

Status Codegen::Generate(const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const {
  // fot UT/ST shape info stub
  std::map<std::string, std::string> shape_info;
  return this->Generate(shape_info, schedule_results, result);
}

Status Codegen::GenerateForInductor(const std::vector<ascir::ScheduleResult>& schedule_results,
                                    CodegenResult &result) const {
  GE_CHK_STATUS_RET(GenerateKernel(schedule_results, result.kernel, true),
    "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(schedule_results);
  result.tiling = GenerateTilingForInductor(schedule_results);
  return ge::SUCCESS;
}

Status Codegen::Generate(const std::map<std::string, std::string> &shape_info,
                         const std::vector<ascir::ScheduleResult>& schedule_results, CodegenResult &result) const {
  GE_CHK_STATUS_RET(GenerateKernel(schedule_results, result.kernel, false),
    "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(schedule_results);
  result.tiling = GenerateTiling(schedule_results, shape_info);
  return ge::SUCCESS;
}

std::string Codegen::GenerateProto(const ascir::HintGraph &graph) const {
  OpProto op = OpProto::FromGraph(graph);
  nlohmann::json j = op;
  return j.dump();
}

std::string Codegen::GenerateTilingData(const std::vector<ascir::ScheduleResult>& schedule_results) const {
  std::stringstream ss;
  ss << TilingData("Autofuse").Generate(schedule_results);
  return ss.str();
}

std::string Codegen::GenerateTilingForInductor(const std::vector<ascir::ScheduleResult>& schedule_results) const {
  return this->tiling_lib_.GenerateForInductor(schedule_results);
}

std::string Codegen::GenerateTiling(const std::vector<ascir::ScheduleResult>& schedule_results,
                                    const std::map<std::string, std::string> &shape_info) const {
  return this->tiling_lib_.Generate(schedule_results, shape_info);
}

std::string Codegen::GenerateInferShape(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                        const std::map<std::string, string> &shape_info) const {
  InfershapeGen gen;
  return gen.GenInferShapeFunc(symbol_shape_str, shape_info);
}

Status Codegen::GenerateKernel(const std::vector<ascir::ScheduleResult>& schedule_results, std::string &result,
                               bool is_inductor) const {
  GE_ASSERT_TRUE(!schedule_results.empty(), "schedule result is empty");
  const auto io_num = schedule_results.front().input_nodes.size() + schedule_results.front().output_nodes.size();
  bool use_list_tensor = io_num >= kMaxUnfoldedIoNum;
  if (is_inductor) {
    use_list_tensor = false;
    GE_ASSERT_TRUE(io_num < kKernelMaxIoNum, "Too many io, io num is %zu", io_num);
  }
  std::string graph_name = ascgen_utils::GenValidName(schedule_results[0].fused_graph_name.GetString());
  GELOGI("kernel_name = %s, num_inputs = %zu, num_outputs = %zu, use list tensor desc = %d",
         graph_name.c_str(), schedule_results.front().input_nodes.size(),
         schedule_results.front().output_nodes.size(),
         static_cast<int32_t>(use_list_tensor));
  std::stringstream ss;
  ss << Kernel::IncludeAndDefines(graph_name, use_list_tensor);
  return Kernel::GenKernelFuncByTilingKey(schedule_results, ss, result, use_list_tensor, is_inductor);
}

std::string Codegen::GenGetKernelAndJson(const std::string& kernel_path, const std::string& json_path) const {
  // 当前只获取kernel，后续计划json也会打包起来
  (void)json_path;
  std::stringstream ss;
  std::string real_kernel_path;
  if (!ascgen_utils::GetRealPath(kernel_path, real_kernel_path)) {
    GELOGE(ge::FAILED, "kernel_path::%s realpath failed", kernel_path.c_str());
    return "";
  }
  std::ifstream kernel_file(real_kernel_path, std::ios::binary | std::ios::ate);
  if (!kernel_file.is_open()) {
    GELOGE(ge::FAILED, "kernel_path::%s open failed", kernel_path.c_str());
    return "";
  }

  std::streamsize kernel_file_size = kernel_file.tellg();
  kernel_file.seekg(0, std::ios::beg);
  std::vector<uint8_t> kernel_data(kernel_file_size);
  kernel_file.read(reinterpret_cast<char*>(kernel_data.data()), kernel_file_size);
  kernel_file.close();

  ss << "#include <cstdint>" << std::endl;
  ss << "#include <cstring>" << std::endl;
  ss << "#include <vector>" << std::endl;
  ss << "extern \"C\" void GetKernelBin(std::vector<char> &kernel_bin) {" << std::endl;
  if (kernel_file_size == 0) {
    ss << "  std::vector<uint8_t> temp_kernel = {};" << std::endl;
    ss << "  return;" << std::endl;
  } else {
    ss << "  std::vector<uint8_t> temp_kernel = {";
    for (uint32_t i = 0; i < kernel_file_size; i++) {
      if (i % ELEMENTS_PER_LINE == 0) {
        ss << std::endl << "    ";
      }
      ss << std::to_string(kernel_data[i]) << ", ";
    }
    ss << "};" << std::endl;

    ss << "  kernel_bin.resize(temp_kernel.size());" << std::endl;
    ss << "  std::memcpy(kernel_bin.data(), temp_kernel.data(), temp_kernel.size() * sizeof(uint8_t));" << std::endl;
  }
  ss << "}";
  return ss.str();
}
