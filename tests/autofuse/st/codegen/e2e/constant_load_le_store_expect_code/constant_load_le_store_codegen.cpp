#include <fstream>

#include "codegen.h"
#include "e2e_constant_load_le_store.h"
#include "e2e_common.h"

int main() {
  ge::AscGraph test_graph("constant_load_le_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  std::vector<ge::AscGraph> test_impl_graphs;
  ConstantLoadLeStore_AfterAutofuse(test_graph, test_impl_graphs);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_constant_load_le_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("constant_load_le_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("constant_load_le_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("autofuse_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result;
  schedule_result.fused_graph_name = ge::AscendString("constant_load_le_store");
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs(test_impl_graphs, schedule_results);
  codegen::CodegenResult result;
  codegen.Generate(test_graph, schedule_results, result);
  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
