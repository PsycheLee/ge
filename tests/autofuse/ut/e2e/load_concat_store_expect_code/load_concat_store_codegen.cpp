#include <fstream>

#include "codegen.h"
#include "e2e_common.h"
#include "e2e_load_concat_store.h"

int main() {

  // case1 向量化轴有2根，concat dim轴是尾轴
  ge::AscGraph test_graph("load_concat_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_concat_storeTilingData t = *(load_concat_storeTilingData*)tiling;
)";
  LoadConcatStore_BeforeAutofuse(test_graph);
  LoadConcatStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("load_concat_store_general_0_nil_0_nil")};
  test_impl_graphs[0].CopyFrom(test_graph);
  LoadConcatStore_AfterGetApiInfo(test_impl_graphs[0]);
  LoadConcatStore_AfterScheduler(test_impl_graphs[0]);
  LoadConcatStore_AfterQueBufAlloc(test_impl_graphs[0]);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_concat_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("load_concat_store_kernel.cpp", std::ios::out);
  std::fstream tiling_file("load_concat_store_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("load_concat_store_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result;
  std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
  InitScheduleResultsByImplGraphs(test_impl_graphs, schedule_results);
  codegen::CodegenResult result;
  codegen.Generate(test_graph, schedule_results, result);
  kernel_file << tilig_stub << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;

  // case2 向量化轴有3根，concat dim轴是中间轴
  ge::AscGraph graph_intermediate_axis("load_concat_store_intermediate_axis");
  std::string tilig_stub_intermediate_axis = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_concat_store_intermediate_axisTilingData t = *(load_concat_store_intermediate_axisTilingData*)tiling;
)";
  LoadConcatStore_BeforeAutofuseConcatInterAxis(graph_intermediate_axis);
  LoadConcatStore_AfterInferOutput(graph_intermediate_axis);

  std::vector<ge::AscGraph> impl_graphs_intermediate_axis = {ge::AscGraph("load_concat_store_general_0_nil_0_nil")};
  impl_graphs_intermediate_axis[0].CopyFrom(graph_intermediate_axis);
  LoadConcatStore_AfterGetApiInfo(impl_graphs_intermediate_axis[0]);
  LoadConcatStore_AfterSchedulerConcatInterAxis(impl_graphs_intermediate_axis[0]);
  LoadConcatStore_AfterQueBufAlloc(impl_graphs_intermediate_axis[0]);

  auto codegen_inter_axis = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_concat_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling_InterAxis"});

  std::fstream kernel_file_inter_axis("load_concat_store_inter_axis_kernel.cpp", std::ios::out);
  std::fstream tiling_file_inter_axis("load_concat_store_inter_axis_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file_inter_axis("load_concat_store_intermediate_axis_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result_intermediate_axis;
  std::vector<ascir::ScheduleResult> schedule_results_intermediate_axis{schedule_result_intermediate_axis};
  InitScheduleResultsByImplGraphs(impl_graphs_intermediate_axis, schedule_results_intermediate_axis);
  codegen_inter_axis.Generate(graph_intermediate_axis, schedule_results_intermediate_axis, result);
  kernel_file_inter_axis << tilig_stub_intermediate_axis << result.kernel;
  tiling_file_inter_axis << result.tiling;
  tiling_data_file_inter_axis << result.tiling_data;

  // case3 向量化轴有3根，concat dim轴是尾轴
  ge::AscGraph graph_3d_last_axis("load_concat_store_3d_last_axis");
  std::string tilig_stub_3d_last_axis = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_concat_store_3d_last_axisTilingData t = *(load_concat_store_3d_last_axisTilingData*)tiling;
)";
  LoadConcatStore_BeforeAutofuse3dLastAxis(graph_3d_last_axis);
  LoadConcatStore_AfterInferOutput(graph_3d_last_axis);

  std::vector<ge::AscGraph> impl_graphs_graph_3d_last_axis = {ge::AscGraph("load_concat_store_general_0_nil_0_nil")};
  impl_graphs_graph_3d_last_axis[0].CopyFrom(graph_3d_last_axis);
  LoadConcatStore_AfterGetApiInfo(impl_graphs_graph_3d_last_axis[0]);
  LoadConcatStore_AfterScheduler3dLastAxis(impl_graphs_graph_3d_last_axis[0]);
  LoadConcatStore_AfterQueBufAlloc(impl_graphs_graph_3d_last_axis[0]);

  auto codegen_3d_last_axis = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_load_concat_store_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling_3d_last_axis"});

  std::fstream kernel_file_3d_last_axis("load_concat_store_3d_last_axis_kernel.cpp", std::ios::out);
  std::fstream tiling_file_3d_last_axis("load_concat_store_3d_last_axis_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file_3d_last_axis("load_concat_store_3d_last_axis_tiling_data.h", std::ios::out);

  ascir::ScheduleResult schedule_result_3d_last_axis;
  std::vector<ascir::ScheduleResult> schedule_results_3d_last_axis{schedule_result_3d_last_axis};
  InitScheduleResultsByImplGraphs(impl_graphs_graph_3d_last_axis, schedule_results_3d_last_axis);
  codegen_3d_last_axis.Generate(graph_3d_last_axis, schedule_results_3d_last_axis, result);
  kernel_file_3d_last_axis << tilig_stub_3d_last_axis << result.kernel;
  tiling_file_3d_last_axis << result.tiling;
  tiling_data_file_3d_last_axis << result.tiling_data;
}
