#include <regex>
#include <map>
#include <fstream>
#include "gtest/gtest.h"
#include "base/base_types.h"
#include "base/model_info.h"
#include "generator/preprocess/args_manager.h"
#include "select_model/stub_regex.h"
#include "test_expr/test_stub.h"
#include "stub/stub_model_info.h"
#include "tiling_code_generator.h"
#include "reuse_group_utils/reuse_group_utils.h"

using namespace att;

extern void AddHeaderGuardToFile(const std::string& file_name, const std::string& macro_name);
class TestSelectModel : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    std::cout << "Test begin." << std::endl;
  }

  void SetUp() override {
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "4", 1);
    TilingModelInfo modelInfos;
    TilingCodeGenConfig config;
    TilingCodeGenerator generator;
    model_info_ = CreateModelInfo();
    auto model_info = GetMatmulL2TileInfo();
    auto op_name = "OpTest3";
    modelInfos.emplace_back(model_info);
    modelInfos.emplace_back(model_info_);
    config.path = "./";
    config.type = TilingImplType::HIGH_PERF;
    config.gen_extra_infos = true;
    config.tiling_data_type_name = "MMTilingData";
    (void)ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, modelInfos);
    generator.GenTilingCode(op_name, modelInfos, config);
    AddHeaderGuardToFile("autofuse_tiling_func_common.h", "__AUTOFUSE_TILING_FUNC_COMMON_H__");
    std::system(std::string("cp ").append(ST_DIR).append("/testcase/tiling_func_select_main.cpp ./ -f").c_str());
    std::system(std::string("cp ").append(ST_DIR).append("/testcase/op_log.h ./ -f").c_str());
    std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/tiling ./ -f").c_str());
    std::system(std::string("cp -r ").append(ST_DIR).append("/testcase/stub/register ./ -f").c_str());
    std::system("g++ -DDEBUG tiling_func_select_main.cpp OpTest3_*_tiling_func.cpp -I ./ -o tiling_func_select_main");
  }

  void TearDown() override {
    unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT");
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }
  ModelInfo model_info_;
};

TEST_F(TestSelectModel, att_test_select_model_01) {
  auto ret = std::system("./tiling_func_select_main 1024 2048 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  std::ifstream file("./info.log");
  std::string str;
  std::string line;

  if (file.is_open()) {
    while (getline(file, line)) {
      str += line + "\n";
    }
    file.close();
  }

  uint64_t used_key = ObtainOutput("tiling_key = (\\d+)");
  EXPECT_EQ(used_key, 0);
}

TEST_F(TestSelectModel, att_test_select_model_03) {
  auto ret = std::system("./tiling_func_select_main 1 1 0 -1 > ./info.log");
  EXPECT_TRUE(ExistOutput("failed"));
}

TEST_F(TestSelectModel, att_test_select_model_04) {
  auto ret = std::system("./tiling_func_select_main 8192 2048 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);
  std::ifstream file("./info.log");
  std::string str;
  std::string line;

  if (file.is_open()) {
    while (getline(file, line)) {
      str += line + "\n";
    }
    file.close();
  }
  uint64_t used_key = ObtainOutput("tiling_key = (\\d+)");
  EXPECT_EQ(used_key, 0);
}

TEST_F(TestSelectModel, att_test_select_model_05)
{
  auto ret = std::system("./tiling_func_select_main 8192 2048 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  uint64_t corenum = ObtainOutput("block_dim = (\\d+)");
  EXPECT_EQ(corenum, 1);
}
