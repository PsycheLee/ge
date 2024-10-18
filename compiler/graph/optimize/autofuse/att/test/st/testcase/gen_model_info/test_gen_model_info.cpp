#include <iostream>
#include "gtest/gtest.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "gen_model_info/stub_graph.h"
#include "base/att_const_values.h"
#include "gen_tiling_impl.h"

using namespace att;
using namespace ge::ascir_op;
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
  std::string op_name = "OpTest";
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
  EXPECT_EQ(generator.GenTilingCode(op_name, model_info_list, config), SUCCESS);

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
  std::string op_name = "OpTest";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);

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
  std::string op_name = "OpTest";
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
  EXPECT_EQ(generator.GenTilingCode(op_name, model_info_list, config), SUCCESS);
  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);
  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, test_with_ctx)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "OpTest";
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterSchedulerSplitBlockFirst(graph);
  FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.with_tiling_ctx= true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, model_info_list, config), SUCCESS);
}

TEST_F(TestGenModelInfo, test_sketch_gen)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "OpTest";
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

TEST_F(TestGenModelInfo, input_check_01)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  query_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 2;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_02)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}};
  query_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 2;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_03)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  query_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 1;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_04)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2, 3}, {3}, {4}};
  query_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 2;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_05)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  std::tuple<ge::AxisPtr, ge::AxisPtr> split = graph.TileSplit(b.id);
  auto bT = *(std::get<0>(split));
  auto bt = *(std::get<1>(split));

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  query_ptr->outputs[0].initial_axis = {bT.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 2;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_06)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = ge::SizeExpr::One();
  auto ZERO = ge::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto M = graph.CreateSizeVar("G", 1, 100000);
  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);
  auto m = graph.CreateAxis("g", M);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = {b.id, n.id, g.id};
  query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = {b.id, n.id, g.id};
  key.y.repeats = {B, N, G};

  auto query_ptr = graph.FindNode("query");
  query_ptr->outputs[0].index = 1;
  query_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  query_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  auto key_ptr = graph.FindNode("key");
  key_ptr->outputs[0].index = 2;
  key_ptr->outputs[0].axis_continuous_map = {{1, 2}, {3}, {4}};
  key_ptr->outputs[0].initial_axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}