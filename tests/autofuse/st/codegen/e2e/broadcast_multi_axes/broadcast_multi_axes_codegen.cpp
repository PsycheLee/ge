#include <fstream>
#include <gtest/gtest.h>
#include <exception>
#include <filesystem>
#include "codegen.h"
#include "e2e_common.h"

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include "e2e_broadcast.h"

std::vector<std::string> splitString(const std::string& input, char delimiter) {
  std::vector<std::string> result;
  std::stringstream ss(input);
  std::string token;

  while (std::getline(ss, token, delimiter)) {
      result.push_back(token);
  }

  return result;
}

class BroadcastMultiAxesST : public testing::Test {
};

TEST_F(BroadcastMultiAxesST, BroadcastMultiAxesCodegen) {

  bool gen_success = true;
  std::string tilig_stub = R"(
    #define REGISTER_TILING_DEFAULT(tiling)
    #define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
    )";
  ge::AscGraph graph_multi_axis("broadcast_multi_axes");
  std::vector<ge::AscGraph> impl_graphs_multi_axis;
  ConstructMultiAxisGraph(graph_multi_axis, impl_graphs_multi_axis, {false,false,true,false,true});

  std::cout<<"ATT_SO_NAME="<<ATT_SO_NAME<<std::endl;
  std::cout<<"KERNEL_SRC_LIST="<<KERNEL_SRC_LIST<<std::endl;
  std::vector<std::string> parts = splitString(KERNEL_SRC_LIST, ':');
  std::string kernel_src_file_name = parts[0];
  std::string tiling_src_file_name = parts[1];
  std::string tiling_data_src_file_name = parts[2];

  try {
    auto codegen = codegen::Codegen(codegen::CodegenOptions{
         // lib + 用例文件夹名 + _gen_tiling.so
        .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTiling"});
    std::fstream kernel_file(kernel_src_file_name, std::ios::out);
    std::fstream tiling_file(tiling_src_file_name, std::ios::out);
    std::fstream tiling_data_file(tiling_data_src_file_name, std::ios::out);

    ascir::ScheduleResult schedule_result;
    schedule_result.fused_graph_name = ge::AscendString("broadcast_multi_axes");
    std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
    InitScheduleResultsByImplGraphs(impl_graphs_multi_axis, schedule_results);
    codegen::CodegenResult result;
    EXPECT_EQ(codegen.Generate(schedule_results, result), 0);
    kernel_file << tilig_stub << result.kernel;
    tiling_file << result.tiling;
    tiling_data_file << result.tiling_data;
  }
  catch (...) {
    gen_success = false;
  }

  EXPECT_EQ(gen_success, true);

  std::string tilig_stub_bab = R"(
    #define REGISTER_TILING_DEFAULT(tiling)
    #define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
    )";
  ge::AscGraph graph_multi_axis_bab("broadcast_multi_axes_bab");
  std::vector<ge::AscGraph> impl_graphs_multi_axis_bab;
  ConstructMultiAxisGraph(graph_multi_axis_bab, impl_graphs_multi_axis_bab, {false,true,false,false,true});

  std::string kernel_src_file_name_bab = "broadcast_multi_axes_kernel_bab.cpp";
  std::string tiling_src_file_name_bab = "broadcast_multi_axes_tiling_bab.cpp";
  std::string tiling_data_src_file_name_bab = "autofuse_tiling_data.h";

  try {
    auto codegen_bab = codegen::Codegen(codegen::CodegenOptions{
         // lib + 用例文件夹名 + _gen_tiling.so
        .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTilingBAB"});
    std::fstream kernel_file_bab(kernel_src_file_name_bab, std::ios::out);
    std::fstream tiling_file_bab(tiling_src_file_name_bab, std::ios::out);
    std::fstream tiling_data_file_bab(tiling_data_src_file_name_bab, std::ios::out);

    ascir::ScheduleResult schedule_result_bab;
    schedule_result_bab.fused_graph_name = ge::AscendString("broadcast_multi_axes_bab");
    std::vector<ascir::ScheduleResult> schedule_results_bab{schedule_result_bab};
    InitScheduleResultsByImplGraphs(impl_graphs_multi_axis_bab, schedule_results_bab);
    codegen::CodegenResult result_bab;
    EXPECT_EQ(codegen_bab.Generate(schedule_results_bab, result_bab), 0);
    kernel_file_bab << tilig_stub_bab << result_bab.kernel;
    tiling_file_bab << result_bab.tiling;
    tiling_data_file_bab << result_bab.tiling_data;
  }
  catch (...) {
    gen_success = false;
  }
}
