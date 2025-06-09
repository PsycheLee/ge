#include "gtest/gtest.h"
#include "base/base_types.h"
#include "base/model_info.h"
#include "generator/preprocess/args_manager.h"
#include "test_expr/test_stub.h"
#include "stub/stub_model_info.h"
#include "tiling_code_generator.h"
#include "generator/decision_tree/decision_tree_gen.h"
#include "reuse_group_utils/reuse_group_utils.h"

using namespace att;

class TestAtt : public ::testing::Test {
 public:
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  
  void SetUp() override {
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "4", 1);
    model_info_ = CreateModelInfo();
  }

  void TearDown() override {
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }
  ModelInfo model_info_;
};

TEST_F(TestAtt, test_generator)
{
  TilingModelInfo modelInfos;
  auto model_info = GetMatmulL2TileInfo();
  auto op_name = "OpTest";
  modelInfos.emplace_back(model_info);
  modelInfos.emplace_back(model_info_);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.tiling_data_type_name = "MMTilingData";
  EXPECT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, modelInfos), ge::SUCCESS);
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), ge::SUCCESS);
  
  auto ret = std::system(std::string("cp ").append(ST_DIR).append("/testcase/tiling_func_main.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(ST_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system("g++ tiling_func_main.cpp OpTest_tiling_func.cpp -I ./ -o tiling_func_main -Werror");
  EXPECT_EQ(ret, 0);

  ret = std::system("./tiling_func_main");
  EXPECT_EQ(ret, 0);
}

TEST_F(TestAtt, test_generator_with_tiling_ctx)
{
  TilingModelInfo modelInfos;
  auto model_info = GetMatmulL2TileInfo();
  auto op_name = "OpTest";
  modelInfos.emplace_back(model_info);
  modelInfos.emplace_back(model_info_);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.with_tiling_ctx= true;
  config.tiling_data_type_name = "MMTilingData";
  TilingCodeGenerator generator;
  EXPECT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, modelInfos), ge::SUCCESS);
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), ge::SUCCESS);
}

TEST_F(TestAtt, test_ceiling_generator)
{
  TilingModelInfo modelInfos;
  auto model_info = CreateCeilingModel();
  auto op_name = "OpTest";
  modelInfos.emplace_back(model_info);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.tiling_data_type_name = "CeilingTilingData";
  TilingCodeGenerator generator;
  EXPECT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, modelInfos), ge::SUCCESS);
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), ge::SUCCESS);
  auto ret = std::system(std::string("cp ").append(ST_DIR).append("/testcase/tiling_func_ceiling.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(ST_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system("g++ tiling_func_ceiling.cpp OpTest_tiling_func.cpp  -I ./ -o tiling_func_main -Werror");
  EXPECT_EQ(ret, 0);

  ret = std::system("./tiling_func_main");
  EXPECT_EQ(ret, 0);
}