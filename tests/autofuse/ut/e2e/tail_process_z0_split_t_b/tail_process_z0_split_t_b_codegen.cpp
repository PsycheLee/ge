#include <fstream>

#include "codegen.h"
#include "e2e_load_abs_store.h"
#include "e2e_common.h"

int main() {
  ge::AscGraph test_graph("load_abs_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_abs_storeTilingData t = *(load_abs_storeTilingData*)tiling;
)";
  LoadAbsStore_BeforeAutofuse_z0_SplitTo_z0TBz0Tbz0t(test_graph);
  LoadAbsStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("load_abs_store_general_0_nil_0_nil")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadAbsStore_AfterScheduler_z0_SplitTo_z0TBz0Tbz0t(test_impl_graphs[0]);
  LoadAbsStore_AfterQueBufAlloc(test_impl_graphs[0]);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_tail_process_z0_split_t_b_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("load_abs_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("load_abs_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("load_abs_store_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result;
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs(test_impl_graphs, schedule_results);
  codegen::CodegenResult result;
  codegen.Generate(test_graph, schedule_results, result);
  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
