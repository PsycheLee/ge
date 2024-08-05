#include <iostream>
#include "gtest/gtest.h"
#include "gen_model_info.h"
#include "test_fa_ascir_graph.h"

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
  void SetUp() override
  {
  }
  void TearDown() override
  {
  }
};

TEST_F(TestGenModelInfo, case0)
{
  std::vector<ascir::Graph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  ascir::Graph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);

  EXPECT_EQ(att::GeneralModelInfo(graphs, model_info_list), att::SUCCESS);
  EXPECT_EQ(att::MakeJson(model_info_list, json_info), att::SUCCESS);
}

TEST_F(TestGenModelInfo, case1)
{
  att::ModelInfo model_info;
  std::string json_info;
  EXPECT_EQ(att::MakeJson(model_info, json_info), att::SUCCESS);
}