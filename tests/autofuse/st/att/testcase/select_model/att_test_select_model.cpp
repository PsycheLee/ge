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
    unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT");
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);
    std::cout << "Test begin." << std::endl;
  }
// void AddHeaderGuardToFile(const std::string& file_name, const std::string& macro_name) {
//     std::string content;
//     std::ifstream in_file(file_name);
//     if (in_file.is_open()) {
//         std::string line;
//         while (std::getline(in_file, line)) {
//             content += line + "\n";
//         }
//         in_file.close();
//     }

//     std::ofstream out_file;
//     out_file.open(file_name, std::ios::out);
//     out_file << "#ifndef " << macro_name << "\n";
//     out_file << "#define " << macro_name << "\n";
//     out_file << "\n";
//     out_file << content;
//     out_file << "\n";
//     out_file << "#endif // " << macro_name << "\n";
//     out_file.close();
// }

  void SetUp() override {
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
    config.scenario_type = TilingScenarioType::ATT_TOOLS;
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
  std::map<uint64_t, double> myMap;

  std::regex pattern("The optimal objection for tilingCaseId (\\d+) is (\\d+).");
  std::sregex_iterator it(str.begin(), str.end(), pattern);
  std::sregex_iterator end;
  while (it != end) {
    uint64_t key = stoi(it->str(1));
    double value = stoi(it->str(2));
    myMap[key] = value;
    it++;
  }

  uint64_t used_key = ObtainOutput("tiling_key = (\\d+)");

  bool has_visited = false;
  for (auto it = myMap.begin(); it != myMap.end(); ++it) {
    if (it->first == used_key) {
      has_visited = true;
      break;
    }
  }
  EXPECT_TRUE(has_visited);

  double min_obj = myMap[used_key];
  for (auto it = myMap.begin(); it != myMap.end(); ++it) {
    if (it->first != used_key) {
      EXPECT_GT(it->second, min_obj);
    }
  }
}

TEST_F(TestSelectModel, att_test_select_model_02) {
  auto ret = std::system("./tiling_func_select_main 8192 2048 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  uint64_t used_key = ObtainOutput("tiling_key = (\\d+)");

  std::string cmd = "./tiling_func_select_main 8192 2048 2048 " + std::to_string(used_key);
  ret = std::system(cmd.c_str());
  EXPECT_EQ(ret, 0);

  uint64_t another_key = 0;
  while (another_key < 2) {
    if (another_key != used_key) {
      break;
    }
    ++another_key;
  }
  std::string cmd2 = "./tiling_func_select_main 8192 2048 2048 " + std::to_string(another_key) + " > ./info.log";
  ret = std::system(cmd2.c_str());
  
  EXPECT_TRUE(ExistOutput("Case select tiling func execute failed."));
}

TEST_F(TestSelectModel, att_test_select_model_03) {
  auto ret = std::system("./tiling_func_select_main 1 1 0 -1 > ./info.log");
  EXPECT_TRUE(ExistOutput("failed"));
}

TEST_F(TestSelectModel, att_test_select_model_04) {
  auto ret = std::system("./tiling_func_select_main 8192 2048 2048 -1 > ./info.log");
  
  std::ifstream file("./info.log");
  std::string str;
  std::string line;

  if (file.is_open()) {
    while (getline(file, line)) {
      str += line + "\n";
    }
    file.close();
  }
  std::map<uint64_t, double> myMap;
  
  std::regex pattern("The optimal objection for tilingCaseId (\\d+) is (\\d+).");
  std::sregex_iterator it(str.begin(), str.end(), pattern);
  std::regex pattern2("Objective value for case(\\d+) is (\\d+).");
  std::sregex_iterator it2(str.begin(), str.end(), pattern2);
  std::sregex_iterator end;
  
  EXPECT_NE(it, end);
  while (it != end) {
    uint64_t key = stoi(it->str(1));
    double value = stoi(it->str(2));
    myMap[key] = value;
    it++;
  }
  
  std::cout << str << std::endl;
  EXPECT_NE(it2, end);
  while (it2 != end) {
    uint64_t key = stoi(it2->str(1));
    double value = stoi(it2->str(2));
    double ratio = (std::abs(myMap[key] - value) / value);
    EXPECT_LE(ratio, 0.05);
    it2++;
  }
}

TEST_F(TestSelectModel, att_test_select_model_05)
{
  auto ret = std::system("./tiling_func_select_main 8192 2048 2048 -1 > ./info.log");
  EXPECT_EQ(ret, 0);

  uint64_t corenum = ObtainOutput("block_dim = (\\d+)");
  EXPECT_EQ(corenum, 20);
}
