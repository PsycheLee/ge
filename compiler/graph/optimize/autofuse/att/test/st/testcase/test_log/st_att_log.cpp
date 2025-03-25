#include <fstream>
#include <regex>
#include "gtest/gtest.h"
#include "base/base_types.h"
#include "base/model_info.h"
#include "generator/preprocess/args_manager.h"
#include "stub/stub_model_info.h"
#include "tiling_code_generator.h"

using namespace att;

class TestAttLog : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT");
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);
    std::cout << "Test begin." << std::endl;
  }

  void SetUp() override {
    TilingModelInfo modelInfos;
    TilingCodeGenConfig config;
    TilingCodeGenerator generator;
    model_info_ = CreateModelInfo();
    auto op_name = "OpTest";
    modelInfos.emplace_back(model_info_);
    config.path = "./";
    config.type = TilingImplType::HIGH_PERF;
    config.gen_extra_infos = true;
    config.scenario_type = TilingScenarioType::ATT_TOOLS;
    config.tiling_data_type_name = "MMTilingData";
    generator.GenTilingCode(op_name, modelInfos, config);
    std::system("cp ../test/st/testcase/tiling_func_attlog_main.cpp ./ -f");
    std::system("cp ../test/st/testcase/op_log.h ./ -f");
    std::system("cp -r ../test/st/testcase/stub/tiling ./ -f");
    std::system("cp -r ../test/st/testcase/stub/register ./ -f");
    std::system("g++ -DDEBUG tiling_func_attlog_main.cpp OpTest_tiling_func.cpp -I ./ -o tiling_func_log_main");
  }

  void TearDown() override {
  }
 ModelInfo model_info_;
};

bool CheckOutput(const std::string& pattern) {
  std::string str;
  std::string line;
  std::ifstream file("./info.log");

  if (file.is_open()) {
    while (getline(file, line)) {
      str += line + "\n";
    }
    file.close();
  }
  std::regex cur_pattern(pattern);
  std::sregex_iterator it(str.begin(), str.end(), cur_pattern);
  std::sregex_iterator end;
  return it != end;
}

TEST_F(TestAttLog, test_att_logd)
{
  auto ret = std::system("./tiling_func_log_main 1024 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  EXPECT_TRUE(CheckOutput("\\[OpTest\\]\\[DEBUG\\]Start initializing the input."));
  EXPECT_TRUE(CheckOutput("\\[OpTest\\]\\[DEBUG\\]\\[PROF\\]The solver executed successfully."));
}

TEST_F(TestAttLog, test_att_logi)
{
  auto ret = std::system("./tiling_func_log_main 1024 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  EXPECT_TRUE(CheckOutput("\\[OpTest\\]\\[INFO\\]The user didn't specify tilingCaseId, iterate all templates."));
}

TEST_F(TestAttLog, test_att_logw)
{
  auto ret = std::system("./tiling_func_log_main 8192 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  EXPECT_TRUE(CheckOutput("\\[OpTest\\]\\[WARNING\\]The solver executed failed."));
}

TEST_F(TestAttLog, test_att_loge)
{
  auto ret = std::system("./tiling_func_log_main 8192 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  EXPECT_TRUE(CheckOutput("\\[OpTest\\]\\[ERROR\\]Failed to execute tiling func."));
}
