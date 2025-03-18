#include <fstream>
#include <gtest/gtest.h>

#include "ascir_utils.h"
#include "codegen.h"
#include "e2e_common.h"
#include "e2e_rmax.h"

using namespace ascir;

std::vector<std::string> splitString(const std::string& input, char delimiter) {
  std::vector<std::string> result;
  std::stringstream ss(input);
  std::string token;

  while (std::getline(ss, token, delimiter)) {
      result.push_back(token);
  }

  return result;
}


class LoadRMaxStoreTest : public testing::Test {
};

TEST_F(LoadRMaxStoreTest, LoadRMaxStoreCodegen) {

bool gen_success = true;
  ge::AscGraph graph("load_rmax_store");
  std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  load_rmax_storeTilingData t = *(load_rmax_storeTilingData*)tiling;
)";
  LoadRmaxStore_BeforeAutofuse(graph, false);

  std::vector<ge::AscGraph> impl_graph = {ge::AscGraph("load_rmax_store_general_0_nil_0_nil")};
  impl_graph[0].CopyFrom(graph);

  LoadRmaxStore_AfterAutofuse(impl_graph[0], false);

  std::cout << utils::DebugImplGraphStr(impl_graph[0]) << std::endl;

  std::vector<std::string> parts = splitString(KERNEL_SRC_LIST, ':');
  std::string kernel_src_file_name = parts[0];      // load_rmax_store_kernel.cpp
  std::string tiling_src_file_name = parts[1];      // load_rmax_store_tiling.cpp
  std::string tiling_data_src_file_name = parts[2]; // load_rmax_store_tiling_data.h

  try {
    codegen::Codegen c(codegen::CodegenOptions{
        .tiling_lib_path = ATT_SO_NAME,
        .tiling_lib_codegen_symbol = "CodegenTiling",
    });
    ascir::ScheduleResult schedule_result;
    std::vector<ascir::ScheduleResult> schedule_results{schedule_result};
    InitScheduleResultsByImplGraphs({impl_graph}, schedule_results);
    codegen::CodegenResult result;
    EXPECT_EQ(c.Generate(graph, schedule_results, result), 0);

    std::fstream kernel_file(kernel_src_file_name, std::ios::out);
    std::fstream tiling_file(tiling_src_file_name, std::ios::out);
    std::fstream tiling_data_file(tiling_data_src_file_name, std::ios::out);

    kernel_file << tilig_stub << result.kernel;
    tiling_file << result.tiling;
    tiling_data_file << result.tiling_data;
  }
  catch (...) {
    gen_success = false;
  }

  EXPECT_EQ(gen_success, true);
}
