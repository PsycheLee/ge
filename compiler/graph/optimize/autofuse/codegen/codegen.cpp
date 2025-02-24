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

CodegenResult Codegen::Generate(const ascir::HintGraph &graph,
                                const std::vector<ascir::ImplGraph>& impl_graphs) const {
  // fot UT/ST shape info stub
  std::map<std::string, std::pair<int64_t,int64_t>> shape_info;
  return this->Generate(graph, shape_info, impl_graphs);
}
CodegenResult Codegen::Generate(const ascir::HintGraph &graph,
                                const std::map<std::string, std::pair<int64_t,int64_t>> &shape_info,
                                const std::vector<ascir::ImplGraph> &impl_graphs) const {
  CodegenResult result;
  auto hint_graph = ascir::utils::DebugHintGraphStr(graph);
  LOG_PRINT("hint graph:\n%s", hint_graph.c_str());
  for (auto impl : impl_graphs) {
    auto impl_graph = ascir::utils::DebugImplGraphStr(impl);
    LOG_PRINT("impl graph:\n%s", impl_graph.c_str());
  }
  result.proto = GenerateProto(graph);
  result.kernel = GenerateKernel(graph, impl_graphs);
  result.tiling_data = GenerateTilingData(graph, impl_graphs);
  result.tiling = GenerateTiling(graph, impl_graphs, shape_info);

  return result;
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

std::string Codegen::GenerateKernel(const ascir::HintGraph &graph, const std::vector<ascir::ImplGraph>& impl_graphs) const {
  std::stringstream ss;

  ss << Kernel::IncludeAndDefines(graph.GetName());

  for (uint32_t i = 0; i < impl_graphs.size(); i++) {
    ascir::ImplGraph kernel_graph(graph.GetName().c_str());
    kernel_graph.CopyFrom(impl_graphs[i]);
    Kernel kernel = Kernel::ParseGraph(kernel_graph);

    ss << kernel.Generate(impl_graphs[i].GetName());
    if (i == (impl_graphs.size() - 1)) {
      ss << kernel.GenKernelFuncByTilingKey(impl_graphs);
    }
  }
  return ss.str();
}
