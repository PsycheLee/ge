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
#include "e2e_broadcast_force_merge.h"
#include "autofuse_config/auto_fuse_config.h"

std::vector<std::string> splitString(const std::string& input, char delimiter) {
  std::vector<std::string> result;
  std::stringstream ss(input);
  std::string token;

  while (std::getline(ss, token, delimiter)) {
      result.push_back(token);
  }

  return result;
}

class BroadcastForceMergeUT : public testing::Test {
};

TEST_F(BroadcastForceMergeUT, BroadcastForceMergeCodegen) {
  setenv("AUTOFUSE_FLAGS", "--autofuse_enable_pgo=true", 1);
  setenv("AUTOFUSE_DFX_FLAGS","--autofuse_pgo_algo=core_select;--autofuse_pgo_step_max=32",1);
  att::AutoFuseConfig::MutableAttStrategyConfig().Init();
  bool gen_success = true;
  ge::AscGraph test_graph("broadcast_force_merge");
  std::string tilig_stub = R"(
    #define REGISTER_TILING_DEFAULT(tiling)
    #define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
    )";
  BroadcastLoadStore_BeforeAutofuse(test_graph);
  BroadcastLoadStore_AfterInferOutput(test_graph);

  std::vector<ge::AscGraph> test_impl_graphs = {ge::AscGraph("broadcast_force_merge_0_nil_1_nil_1")};
  test_impl_graphs[0].CopyFrom(test_graph);
  BroadcastLoadStore_AfterGetApiInfo(test_impl_graphs[0]);
  BroadcastLoadStore_AfterScheduler_z1_SplitTo_z0z1TBz0z1Tbz1t(test_impl_graphs[0]);
  BroadcastLoadStore_AfterQueBufAlloc(test_impl_graphs[0]);

  std::cout<<"ATT_SO_NAME="<<ATT_SO_NAME<<std::endl;
  std::cout<<"KERNEL_SRC_LIST="<<KERNEL_SRC_LIST<<std::endl;
  std::vector<std::string> parts = splitString(KERNEL_SRC_LIST, ':');
  std::string kernel_src_file_name = parts[0];      // load_abs_store_kernel.cpp
  std::string tiling_src_file_name = parts[1];      // load_abs_store_tiling.cpp
  std::string tiling_data_src_file_name = parts[2]; // autofuse_tiling_data.h
  att::AutoFuseConfig::MutablePgoStrategyConfig().is_first_init = true;

  try {
    auto codegen = codegen::Codegen(codegen::CodegenOptions{
         // lib + 用例文件夹名 + _gen_tiling.so
        .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTiling", .using_att_calc_qbt_size = false});
    std::fstream kernel_file(kernel_src_file_name, std::ios::out);
    std::fstream tiling_file(tiling_src_file_name, std::ios::out);
    std::fstream tiling_data_file(tiling_data_src_file_name, std::ios::out);

    ascir::ScheduledResult schedule_result;
    std::vector<ascir::ScheduledResult> schedule_results{schedule_result};
    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = ge::AscendString("broadcast_force_merge");
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    InitScheduleResultsByImplGraphs(test_impl_graphs, fused_schedule_result);
    codegen::CodegenResult result;
    EXPECT_EQ(codegen.Generate(fused_schedule_result, result), 0);
    kernel_file << tilig_stub << result.kernel;
    tiling_file << result.tiling;
    tiling_data_file << result.tiling_data;
    EXPECT_EQ(att::AutoFuseConfig::GetPgoStrategyConfig().enable_autofuse_pgo, "true");
    EXPECT_EQ(att::AutoFuseConfig::GetPgoStrategyConfig().autofuse_pgo_algo_select, "core_select");
    EXPECT_EQ(att::AutoFuseConfig::GetPgoStrategyConfig().autofuse_pgo_algo_step_max, 32);
    unsetenv("AUTOFUSE_FLAGS");
    unsetenv("AUTOFUSE_DFX_FLAGS");
  }
  catch (...) {
    gen_success = false;
  }

  EXPECT_EQ(gen_success, true);
}
