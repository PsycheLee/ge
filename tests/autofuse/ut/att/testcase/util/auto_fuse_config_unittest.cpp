/** Copyright (C) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed unde the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the license is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and limitations under the License.
*/
#include <gtest/gtest.h>
#include <string>
#include <fstream>
#define private public
#include "autofuse_config/auto_fuse_config.h"
using namespace ge;
namespace att
{
class AutoFuseConfigTest: public testing::Test {
public:
 void SetUp() override {
 }
 void TearDown() override {
 }
};

TEST_F(AutoFuseConfigTest, SetTilingAlgorithmToAxesReorder) {
  setenv(kExperimentalAutofusionAttTilingAlgorithm, "AxesReorder", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.tiling_algorithm, "AxesReorder");
  unsetenv(kExperimentalAutofusionAttTilingAlgorithm);
}

TEST_F(AutoFuseConfigTest, SetTilingAlgorithmDefault) {
  setenv(kExperimentalAutofusionAttTilingAlgorithm, "xxx", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.tiling_algorithm, "HighPerf");
  unsetenv(kExperimentalAutofusionAttTilingAlgorithm);
}

TEST_F(AutoFuseConfigTest, SetMaxIterNumValid) {
  setenv(kExperimentalAutofusionAttMaxIterNum, "1000", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  constexpr int64_t kExpectMaxIterNum = 1000;
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.max_iter_num, kExpectMaxIterNum);
  unsetenv(kExperimentalAutofusionAttMaxIterNum);
}

TEST_F(AutoFuseConfigTest, SetMaxIterNumInvalidDefault) {
  setenv(kExperimentalAutofusionAttMaxIterNum, "-1000", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  // default is 100
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.max_iter_num, 100);
  unsetenv(kExperimentalAutofusionAttMaxIterNum);
}

TEST_F(AutoFuseConfigTest, SetSolutionAccuracyLevelValid) {
  setenv(kExperimentalAutofusionAttSolutionAccuracyLevel, "1", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.solution_accuracy_level, 1);
  unsetenv(kExperimentalAutofusionAttSolutionAccuracyLevel);
}

TEST_F(AutoFuseConfigTest, SetSolutionAccuracyLevelInvalidDefault) {
  setenv(kExperimentalAutofusionAttSolutionAccuracyLevel, "-1000", 1);
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init(""), ge::SUCCESS);
  // default is 100
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.solution_accuracy_level, 0);
  unsetenv(kExperimentalAutofusionAttSolutionAccuracyLevel);
}

TEST_F(AutoFuseConfigTest, SetIniValid) {
  std::ofstream config_file("config.txt");
  if (config_file.is_open()) {
    config_file << "Experimental.Autofusion.att.tiling_algorithm = \"AxesReorder\"" << std::endl;
    config_file << "experimental.autofusion.att.max_iter_num = 20" << std::endl;
    config_file << "experimental.autofusion.att.solution_accuracy_level = 1" << std::endl;
    config_file.close();
    std::cout << "Configuration information has been written to config.txt." << std::endl;
  } else {
    std::cerr << "Unable to open file." << std::endl;
  }
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init("config.txt"), ge::SUCCESS);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.tiling_algorithm, "AxesReorder");
  constexpr int64_t kExpectMaxIterNum = 20;
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.max_iter_num, kExpectMaxIterNum);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.solution_accuracy_level, 1);
}

TEST_F(AutoFuseConfigTest, SetIniInValid) {
  std::ofstream config_file("config.txt");
  if (config_file.is_open()) {
    config_file << "Experimental.Autofusion.att.tiling_algorithm = \"AxesReorder\"" << std::endl;
    config_file << "experimental.autofusion.att.max_iter_num = -1000" << std::endl;
    config_file << "experimental.autofusion.att.solution_accuracy_level = 1" << std::endl;
    config_file.close();
    std::cout << "Configuration information has been written to config.txt." << std::endl;
  } else {
    std::cerr << "Unable to open file." << std::endl;
  }
  ASSERT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.Init("config.txt"), ge::SUCCESS);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.tiling_algorithm, "AxesReorder");
  constexpr int64_t kExpectMaxIterNum = 100;
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.max_iter_num, kExpectMaxIterNum);
  EXPECT_EQ(ge::AutoFuseConfig::Instance().att_strategy_config_.solution_accuracy_level, 1);
}
} //namespace