#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>
#include "codegen.h"
#include "e2e_common.h"

namespace {
constexpr size_t kKernelFileIndex = 0;
constexpr size_t kTilingFileIndex = 1;
constexpr size_t kTilingDataFileIndex = 2;
constexpr size_t kExpectedKernelSrcCount = 3;
const char *kTilingHeadFileName = "autofuse_tiling_func_common.h";

const char *kTilingStub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";

const char *kOptilingGetTiling4ArgStub = R"(
namespace optiling {
static bool GetTiling(AutofuseTilingData &tiling_data, int32_t tilingCaseId, void *, std::vector<CandidateSolution> *candidates) {
  (void)tiling_data;
  (void)tilingCaseId;
  (void)candidates;
  return true;
}
}
)";

std::vector<std::string> SplitString(const std::string &input, char delimiter) {
  std::vector<std::string> result;
  std::stringstream ss(input);
  std::string token;
  while (std::getline(ss, token, delimiter)) {
    result.push_back(token);
  }
  return result;
}

class InductorTopnMultiGroupTest : public testing::Test {
};

TEST_F(InductorTopnMultiGroupTest, CodegenContainsGenerateTopnSolutionsWithMultiGroupSupport) {
  auto parts = SplitString(KERNEL_SRC_LIST, ':');
  ASSERT_EQ(parts.size(), kExpectedKernelSrcCount);

  ge::AscGraph graph1("graph1");
  ge::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group1);
  schedule_result.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::string kTilingKey = "tiling_def_and_tiling_const";
  codegen::TilingLib tiling_lib("test", "test");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(kTilingKey) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(kTilingKey);

  std::fstream tiling_file(parts[kTilingFileIndex], std::ios::out);
  std::fstream tiling_data_file(parts[kTilingDataFileIndex], std::ios::out);
  std::fstream kernel_file(parts[kKernelFileIndex], std::ios::out);
  std::fstream tiling_head_file(kTilingHeadFileName, std::ios::out);
  ASSERT_TRUE(tiling_file.is_open());
  ASSERT_TRUE(tiling_data_file.is_open());
  ASSERT_TRUE(kernel_file.is_open());
  ASSERT_TRUE(tiling_head_file.is_open());
  tiling_file << tiling_impl << std::endl;
  tiling_file << kOptilingGetTiling4ArgStub;
  std::stringstream tiling_data_ss;
  tiling_data_ss << codegen::TilingData("Autofuse").Generate(fused_schedule_result);
  tiling_data_file << tiling_data_ss.str();
  kernel_file << kTilingStub;
  auto it = tiling_files.find("TilingHead");
  if (it != tiling_files.end()) {
    tiling_head_file << it->second;
  }

  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("const std::vector<std::map<std::string, std::string>> &input_configs"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::string GetTilingDataRepr("), std::string::npos);
  EXPECT_NE(tiling_impl.find("graph0_result0_g0_tiling_data.get_tiling_key()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("graph0_result0_g1"), std::string::npos);
  EXPECT_NE(tiling_impl.find("SelectTopnCandidateSolutions(candidate_solutions, topn);"), std::string::npos);
  EXPECT_NE(tiling_impl.find("AutofuseCollectCandidateSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("group_case_ids.push_back"), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr(&candidate.tiling_data) == default_repr"), std::string::npos);
  // ATT search semantics visible in generated code
  EXPECT_NE(tiling_impl.find("CollectCandidateSolution("), std::string::npos);
}
}  // namespace
