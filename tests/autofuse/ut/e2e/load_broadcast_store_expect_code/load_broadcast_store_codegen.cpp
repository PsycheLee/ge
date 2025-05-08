#include <fstream>

#include "ascir_utils.h"
#include "codegen.h"
#include "e2e_common.h"
#include "e2e_broadcast.h"

using namespace ascir;
int main(int argc, char *argv[]) {
  ge::AscGraph graph("load_broadcast_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  LoadBroadcastStore_BeforeAutofuse(graph, 0, ge::DT_FLOAT);

  ge::AscGraph impl_graph("load_broadcast_store_general_0_nil_0_nil");
  impl_graph.CopyFrom(graph);
  LoadBroadcastStore_AfterAutofuse(impl_graph, 0, ge::DT_FLOAT);

  std::cout << utils::DebugImplGraphStr(impl_graph) << std::endl;

  codegen::Codegen c(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_broadcast_store_codegen_tiling_gen.so",
      .tiling_lib_codegen_symbol = "CodegenTiling",
  });
  ascir::ScheduleResult schedule_result;
  schedule_result.fused_graph_name = ge::AscendString("load_broadcast_store");
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs({impl_graph}, schedule_results);
  codegen::CodegenResult result;
  c.Generate(graph, schedule_results, result);

  std::fstream kernel_file("load_broadcast_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("load_broadcast_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("autofuse_tiling_data.h", std::ios::out);

  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;

  ge::AscGraph graph_int64("load_broadcast_store_int64");
  std::string tilig_stub_int64 = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  LoadBroadcastStore_BeforeAutofuse(graph_int64, 0, ge::DT_INT64);

  ge::AscGraph impl_graph_int64("load_broadcast_store_int64_general_0_nil_0_nil");
  impl_graph_int64.CopyFrom(graph_int64);
  LoadBroadcastStore_AfterAutofuse(impl_graph_int64, 0, ge::DT_INT64);

  std::cout << utils::DebugImplGraphStr(impl_graph_int64) << std::endl;

  codegen::Codegen c_int64(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_broadcast_store_codegen_tiling_gen.so",
      .tiling_lib_codegen_symbol = "CodegenTiling_int64",
  });
  ascir::ScheduleResult schedule_result_int64;
  schedule_result_int64.fused_graph_name = ge::AscendString("load_broadcast_store_int64");
  std::vector<ascir::ScheduleResult> schedule_results_int64{schedule_result_int64};
  InitScheduleResultsByImplGraphs({impl_graph_int64}, schedule_results_int64);
  if (c_int64.Generate(graph_int64, schedule_results_int64, result) != ge::SUCCESS) {
    std::cout<<"graph_uint8 generate faild"<<std::endl;
  }

  std::fstream kernel_file_int64("load_broadcast_store_int64_kernel.cpp", std::ios::out);
  std::fstream tiling_file_int64("load_broadcast_store_int64_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file_int64("autofuse_tiling_data.h", std::ios::out);

  kernel_file_int64 << tilig_stub_int64 << result.kernel;
  tiling_file_int64 << result.tiling;
  tiling_data_file_int64 << result.tiling_data;

  ge::AscGraph graph_uint8("load_broadcast_store_uint8");
  std::string tilig_stub_uint8 = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  LoadBroadcastStore_BeforeAutofuse(graph_uint8, 0, ge::DT_UINT8);

  ge::AscGraph impl_graph_uint8("load_broadcast_store_uint8_general_0_nil_0_nil");
  impl_graph_uint8.CopyFrom(graph_uint8);
  LoadBroadcastStore_AfterAutofuse(impl_graph_uint8, 0, ge::DT_UINT8);

  std::cout << utils::DebugImplGraphStr(impl_graph_uint8) << std::endl;

  codegen::Codegen c_uint8(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_broadcast_store_codegen_tiling_gen.so",
      .tiling_lib_codegen_symbol = "CodegenTiling_uint8",
  });
  ascir::ScheduleResult schedule_result_uint8;
  schedule_result_uint8.fused_graph_name = ge::AscendString("load_broadcast_store_uint8");
  std::vector<ascir::ScheduleResult> schedule_results_uint8{schedule_result_uint8};
  InitScheduleResultsByImplGraphs({impl_graph_uint8}, schedule_results_uint8);
  if (c_uint8.Generate(graph_uint8, schedule_results_uint8, result) != ge::SUCCESS) {
    std::cout<<"graph_uint8 generate faild"<<std::endl;
  }
  
  std::fstream kernel_file_uint8("load_broadcast_store_uint8_kernel.cpp", std::ios::out);
  std::fstream tiling_file_uint8("load_broadcast_store_uint8_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file_uint8("autofuse_tiling_data.h", std::ios::out);

  kernel_file_uint8 << tilig_stub_uint8 << result.kernel;
  tiling_file_uint8 << result.tiling;
  tiling_data_file_uint8 << result.tiling_data;

  return 0;
}
