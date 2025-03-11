#include <fstream>

#include "ascir_utils.h"
#include "codegen.h"
#include "e2e_common.h"
#include "e2e_broadcast.h"

using namespace ascir;

int main(int argc, char *argv[]) {
  ge::AscGraph graph("load_broadcast_axis_s1_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_broadcast_axis_s1_storeTilingData t = *(load_broadcast_axis_s1_storeTilingData*)tiling;
)";
  LoadBroadcastStore_BeforeAutofuse(graph, 1, ge::DT_FLOAT);

  ge::AscGraph impl_graph("load_broadcast_axis_s1_store_general_0_nil_0_nil");
  impl_graph.CopyFrom(graph);
  LoadBroadcastStore_AfterAutofuse(impl_graph, 1, ge::DT_FLOAT);

  std::cout << utils::DebugImplGraphStr(impl_graph) << std::endl;

  codegen::Codegen c(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_broadcast_axis_s1_store_codegen_tiling_gen.so",
      .tiling_lib_codegen_symbol = "CodegenTiling",
  });
  ascir::ScheduleResult schedule_result;
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs({impl_graph}, schedule_results);
  codegen::CodegenResult result;
  c.Generate(graph, schedule_results, result);

  std::fstream kernel_file("load_broadcast_axis_s1_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("load_broadcast_axis_s1_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("load_broadcast_axis_s1_store_tiling_data.h", std::ios::out);

  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;

  return 0;
}
