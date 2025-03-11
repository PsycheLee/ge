#include <fstream>
#include "e2e_common.h"
#include "codegen.h"
#include "e2e_load_zeros_like_store.h"

int main() {
  ge::AscGraph test_graph("load_zeros_like_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_zeros_like_storeTilingData t = *(load_zeros_like_storeTilingData*)tiling;
)";
  LoadZerosLikeStore_BeforeAutofuse(test_graph);
  LoadZerosLikeStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("load_zeros_like_store_general_0_nil_0_nil")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadZerosLikeStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadZerosLikeStore_AfterScheduler_z0z1z2_splitTo_z0z1TBz0z1Tbz1tz2(test_impl_graphs[0]);
  LoadZerosLikeStore_AfterQueBufAlloc(test_impl_graphs[0]);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_zeros_like_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("load_zeros_like_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("load_zeros_like_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("load_zeros_like_store_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result;
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs(test_impl_graphs, schedule_results);
  codegen::CodegenResult result;
  codegen.Generate(test_graph, schedule_results, result);
  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
