#include <fstream>

#include "codegen.h"
#include "e2e_broadcast.h"
#include "e2e_common.h"

int main() {
  ge::AscGraph graph("broadcast_merge_axis");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  broadcast_merge_axisTilingData t = *(broadcast_merge_axisTilingData*)tiling;
)";
  std::vector<ge::AscGraph> impl_graphs;

  ConstructGraph(graph, impl_graphs);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_broadcast_merge_axis_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("broadcast_merge_axis_kernel.cpp", std::ios::out);
  std::fstream tiling_file("broadcast_merge_axis_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("broadcast_merge_axis_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result;
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs(impl_graphs, schedule_results);
  codegen::CodegenResult result;
  std::map<std::string, std::pair<int64_t,int64_t>> shape_info;
  codegen.Generate(graph, shape_info, schedule_results, result);
  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
