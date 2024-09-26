#include <iostream>
#include "gtest/gtest.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "gen_model_info/stub_graph.h"
#include "base/att_const_values.h"
#include "gen_tiling_impl.h"

using namespace att;
class TestGenModelInfo : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
     // Code here will be called immediately after the constructor (right
     // before each test).
  }

  void TearDown() override {
     // Code here will be called immediately after each test (right
     // before the destructor).
  }
};

TEST_F(TestGenModelInfo, case0)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(model_info_list, config), SUCCESS);

  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/tiling ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/register ./ -f");
  EXPECT_EQ(ret, 0);

  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);

  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, case0_gen_tiling_impl)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;
  EXPECT_EQ(att::GenTilingImpl(graphs, options), true);

  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  ret = std::system("sed -i 's/TilingData/graphTilingData/g' tiling_func_main_fa.cpp");
  ret = std::system("cp -r ../test/st/testcase/stub/tiling ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/register ./ -f");
  EXPECT_EQ(ret, 0);

  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);

  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, case1)
{
  std::vector<ge::AscGraph> graphs;

  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);
  GetApiTilingInfo(graph, "TilingData");
  for (auto node_tiling : ApiTilingMgr::Instance().GetApiTilingFunc(0u)) {
    std::cout  << node_tiling.first << " " << node_tiling.second << std::endl;
  }
  for (auto node_tiling : ApiTilingMgr::Instance().GetApiTilingDataType(0u)) {
    std::cout  << node_tiling.first << " " << node_tiling.second.first << " " << node_tiling.second.second << std::endl;
  }
}

TEST_F(TestGenModelInfo, case2_axes_tiling_data_gen)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterSchedulerSplitBlockFirst(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(model_info_list, config), SUCCESS);
  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);
  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, test_sketch_gen)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;
  options[kDumpDebugInfo] = "./";
  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}