#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <regex>
#include <map>
#include "gtest/gtest.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "gen_model_info/stub_graph.h"
#include "base/att_const_values.h"
#include "gen_tiling_impl.h"

using namespace att;
namespace {
constexpr const char *kTilingDataPath = "./test/sample/gen_data_st/OpTest_tiling_data.h";
constexpr const char *kTilingFuncPath = "./test/sample/gen_data_st/OpTest_tiling_func.cpp";
constexpr const char *kInputJsonFile = "./test/sample/gen_data_st/input_shapes.json";
}
class TestAttE2e : public ::testing::Test {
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
    auto ret = std::system("./test/sample/build.sh --build_type=clean");
    // Code here will be called immediately after the constructor (right
    // before each test).
    system("../sample/install.sh ./test/");
  }

  void TearDown() override {
    // Code here will be called immediately after each test (right
    // before the destructor).
    system("./test/sample/build.sh --build_type=clean");
    system("rm -rf ./test/sample/");
  }
};

std::string ReadFile(const std::string& filename) {
  std::ifstream file(filename, std::ios::binary);
  std::string content;

  if (file) {
    std::ostringstream ss;
    ss << file.rdbuf();
    content = ss.str();
  }
  file.close();
  return content;
}

std::map<std::string, std::string> ParseKeyValuePairs(const std::string& log) {
  std::map<std::string, std::string> keyValuePairs;
  std::regex keyValuePairRegex("(\\w+)=([\\w]+)"); // 正则表达式匹配键值对
  std::sregex_iterator begin(log.begin(), log.end(), keyValuePairRegex);
  std::sregex_iterator end;

  for (std::sregex_iterator i = begin; i != end; ++i) {
    std::smatch match = *i;
    std::string key = match.str(1);
    std::string value = match.str(2);
    keyValuePairs[key] = value;
  }
  return keyValuePairs;
}

bool FileExists(const std::string& filename) {
  std::ifstream file(filename);
  return file.good();
}

std::string GetGenCodeCmd(const std::string &op_type) {
  std::string build_cmd("./test/sample/build.sh --build_type=gen --target=code");
  build_cmd.append(" --example=").append(op_type);
#ifdef ASCEND_INSTALL_PATH
  build_cmd.append(" --ascend_install_path=").append(ASCEND_INSTALL_PATH);
#endif
  std::cout << "build_cmd=" << build_cmd << std::endl;
  return build_cmd;
}

std::string GetGenCodeWithCtxCmd(const std::string &op_type) {
  std::string build_cmd("./test/sample/build.sh --build_type=gen --target=code_with_ctx");
  build_cmd.append(" --example=").append(op_type);
#ifdef ASCEND_INSTALL_PATH
  build_cmd.append(" --ascend_install_path=").append(ASCEND_INSTALL_PATH);
#endif
  std::cout << "build_cmd=" << build_cmd << std::endl;
  return build_cmd;
}

std::string GetGenDataCmd() {
  std::string build_cmd("./test/sample/build.sh --build_type=gen --target=data");
#ifdef ASCEND_INSTALL_PATH
  build_cmd.append(" --ascend_install_path=").append(ASCEND_INSTALL_PATH);
#endif
  std::cout << "build_cmd=" << build_cmd << std::endl;
  return build_cmd;
}


TEST_F(TestAttE2e, test_flash_attention_001) {
  auto ret = std::system(GetGenCodeCmd("flash_attention").c_str());
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kTilingDataPath));
  ASSERT_TRUE(FileExists(kTilingFuncPath));
  ret = std::system("sed -i 's|// TODO 用户可根据期望获取的数据，打印不同输出的值|"
      "ATTLOGI(\"Get tiling data:get_block_dim=%u, get_s2t_size=%u, get_s1t_size=%u, get_bngs1Tb_size=%u, get_s1tt_size=%u, get_s1tt_size=%u, get_s1tt2_size=%u\", tiling_data.get_block_dim(), tiling_data.get_s2t_size(), tiling_data.get_s1t_size(), tiling_data.get_bngs1Tb_size(), tiling_data.get_s1tt_size(), tiling_data.get_s1tt_size(), tiling_data.get_s1tt2_size());|' ./test/sample/gen_data_st/exec_tiling_func.cpp");
  EXPECT_EQ(ret, 0);
  ret = std::system(GetGenDataCmd().append(" | grep 'Get tiling data' | tee result.txt").c_str());
  EXPECT_EQ(ret, 0);
  auto read_string = ReadFile("./result.txt");
  std::map<std::string, std::string> result = ParseKeyValuePairs(read_string);
  std::map<std::string, int32_t> expect_min_res = {
      {"get_bngs1Tb_size", 1},
      {"get_s1t_size", 1},
      {"get_s1tt2_size", 1},
      {"get_s1tt_size", 1},
      {"get_s2t_size", 1}
  };
  for (const auto &pair : expect_min_res) {
    EXPECT_TRUE(pair.second <= std::stoi(result[pair.first]));
  }
  ret = std::system("rm result.txt");
}

TEST_F(TestAttE2e, test_empty_project_002) {
  std::string build_cmd("./test/sample/build.sh --build_type=gen --target=code");
#ifdef ASCEND_INSTALL_PATH
  build_cmd.append(" --ascend_install_path=").append(ASCEND_INSTALL_PATH);
#endif
  auto ret = std::system(build_cmd.c_str());
  EXPECT_NE(ret, 0);
  ASSERT_FALSE(FileExists("./test/sample/gen_data_st/tiling_data.h"));
  ASSERT_FALSE(FileExists("./test/sample/gen_data_st/tiling_func.cpp"));
}

TEST_F(TestAttE2e, test_elementwise_gelu_003) {
  auto ret = std::system(GetGenCodeCmd("gelu").c_str());
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kTilingDataPath));
  ASSERT_TRUE(FileExists(kTilingFuncPath));
  ret = std::system("sed -i 's|// TODO 用户可根据期望获取的数据，打印不同输出的值|"
                    "ATTLOGI(\"Get tiling data:get_ndb_size=%u, get_ndbt_size=%u, get_ND=%u, get_block_dim=%u\", tiling_data.get_ndb_size(), tiling_data.get_ndbt_size(), tiling_data.get_ND(), tiling_data.get_block_dim());|' ./test/sample/gen_data_st/exec_tiling_func.cpp");
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kInputJsonFile));
  std::string input_json_str = R"(
{
    "input_shapes": [
        {
            "axes": [
                [
                    "ND",
                    1024
                ]
            ],
            "tiling_key": 0
        }
    ]
}
      )";
  std::ofstream input_json(kInputJsonFile);
  ASSERT_TRUE(input_json.is_open());
  input_json << input_json_str;
  input_json.close();
  ret = std::system(GetGenDataCmd().append(" | grep 'Get tiling data' | tee result.txt").c_str());
  EXPECT_EQ(ret, 0);
  auto read_string = ReadFile("./result.txt");
  std::map<std::string, std::string> result = ParseKeyValuePairs(read_string);
  std::map<std::string, int32_t> expect_min_res = {
      {"get_ndb_size", 1},
      {"get_ndbt_size", 1},
      {"get_ND", 1},
      {"get_block_dim", 1}
  };
  for (const auto &pair : expect_min_res) {
    EXPECT_TRUE(pair.second <= std::stoi(result[pair.first]));
  }
  ret = std::system("rm result.txt");
}

TEST_F(TestAttE2e, test_flash_attention_with_ctx_004) {
  auto ret = std::system(GetGenCodeWithCtxCmd("flash_attention").c_str());
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kTilingDataPath));
  ASSERT_TRUE(FileExists(kTilingFuncPath));
}

TEST_F(TestAttE2e, test_gelu_with_ctx_005) {
  auto ret = std::system(GetGenCodeWithCtxCmd("gelu").c_str());
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kTilingDataPath));
  ASSERT_TRUE(FileExists(kTilingFuncPath));
}

TEST_F(TestAttE2e, test_elementwise_gelu_v2_006) {
  auto ret = std::system(GetGenCodeCmd("gelu_v2").c_str());
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kTilingDataPath));
  ASSERT_TRUE(FileExists(kTilingFuncPath));
  ret = std::system("sed -i 's|// TODO 用户可根据期望获取的数据，打印不同输出的值|"
                    "ATTLOGI(\"Get tiling data:get_ndb_size=%u, get_ndbt_size=%u, get_ND=%u, get_block_dim=%u\", tiling_data.get_ndb_size(), tiling_data.get_ndbt_size(), tiling_data.get_ND(), tiling_data.get_block_dim());|' ./test/sample/gen_data_st/exec_tiling_func.cpp");
  EXPECT_EQ(ret, 0);
  ASSERT_TRUE(FileExists(kInputJsonFile));
  std::string input_json_str = R"(
  {
      "input_shapes": [
          {
              "axes": [
                  [
                      "ND",
                      1024
                  ]
              ],
              "tiling_key": 0
          }
      ]
  }
        )";
  std::ofstream input_json(kInputJsonFile);
  ASSERT_TRUE(input_json.is_open());
  input_json << input_json_str;
  input_json.close();
  ret = std::system(GetGenDataCmd().append(" | grep 'Get tiling data' | tee result.txt").c_str());
  EXPECT_EQ(ret, 0);
  auto read_string = ReadFile("./result.txt");
  std::map<std::string, std::string> result = ParseKeyValuePairs(read_string);
  std::map<std::string, int32_t> expect_min_res = {
      {"get_ndb_size", 1},
      {"get_ndbt_size", 1},
      {"get_ND", 1},
      {"get_block_dim", 1}
  };
  for (const auto &pair : expect_min_res) {
    EXPECT_TRUE(pair.second <= std::stoi(result[pair.first]));
  }
  ret = std::system("rm result.txt");
}

