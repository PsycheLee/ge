/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <map>
#include <string>
#include <vector>

#define protected public
#define private public
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_common.h"
#include "common/fe_utils.h"
#include "pass_manager.h"
#include "common/util/op_info_util.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "platform/platform_info.h"
#include "common/platform_utils.h"
#undef protected
#undef private
using namespace std;
using namespace ge;
using namespace fe;
namespace fe {
class fixpipe_common_st : public testing::Test {
 public:
 protected:
  static void SetUpTestCase() {
    std::string soc_version = "Ascend310B1";
    PlatformInfoManager::Instance().opti_compilation_info_.soc_version = soc_version;
    PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(soc_version);
    PlatformUtils::Instance().soc_version_ = soc_version;
  }
  void SetUp() {}
  void TearDown() {}
};

TEST_F(fixpipe_common_st, CalDSize01) {
  size_t data_size;
  data_size = CalDSize(ge::DT_FLOAT);
  EXPECT_EQ(sizeof(uint32_t), data_size);
  data_size = CalDSize(ge::DT_FLOAT16);
  EXPECT_EQ(sizeof(uint16_t), data_size);
  data_size = CalDSize(ge::DT_UINT8);
  EXPECT_EQ(sizeof(uint8_t), data_size);
}

TEST_F(fixpipe_common_st, split01) {
  std::string input = "normal_relu,scalar_relu,vector_relu,clip_relu";
  std::vector<std::string> outputs = Split(input, ",");
  EXPECT_EQ("normal_relu", outputs[0]);
  EXPECT_EQ("scalar_relu", outputs[1]);
  EXPECT_EQ("vector_relu", outputs[2]);
  EXPECT_EQ("clip_relu", outputs[3]);
}

TEST_F(fixpipe_common_st, ReadPlatFormConfig01) {
  std::map<std::string, std::map<std::string, std::vector<CONFIGDTYPE>>> fixpipe_map_;
  std::vector<std::string> unit_list;
  std::map<std::string, std::vector<std::string>> depends_units;
  bool ret = ReadPlatFormConfig(false, unit_list, depends_units, fixpipe_map_);
  for (auto iter : fixpipe_map_) {
    std::cout << "  unit_name = " << iter.first << std::endl;
    for (auto iiter : iter.second) {
      std::cout << "      opname = " << iiter.first << std::endl;
      for (auto iiiter : iiter.second) {
        std::cout << "          issecond = " << iiiter.has_output_dtype
                  << "  first = " << static_cast<int>(iiiter.input_dtype)
                  << "  second = " << static_cast<int>(iiiter.output_dtype) << std::endl;
      }
    }
  }
  for (auto iter : depends_units) {
    std::cout << "unit_name = " << iter.first << std::endl;
    for (auto iiter : iter.second) {
      std::cout << "depend unit_name = " << iiter << std::endl;
    }
  }
  EXPECT_EQ(true, ret);
}

TEST_F(fixpipe_common_st, ReadPlatFormConfig02) {
  std::string FIXPIPE_CONFIG_KEY = "Intrinsic_fix_pipe_";
  std::string UINT_LIST_NAME = "unit_list";
  std::string FUNC_LIST = "_func_list";
  std::string soc_version = "Ascend310B1";

  PlatFormInfos platform_infos;
  OptionalInfos opti_compilation_infos;
  if (PlatformInfoManager::Instance().GetPlatformInfos(soc_version, platform_infos, opti_compilation_infos) ==
      SUCCESS) {
    std::map<std::string, std::vector<std::string>> inputmap_ = opti_compilation_infos.GetFixPipeDtypeMap();
    for (auto iter = inputmap_.begin(); iter != inputmap_.end(); iter++) {
      std::string key = iter->first;
      std::vector<std::string> dtype_vector = iter->second;
      std::cout << "fixpipe_test 3.1 key = " << key << std::endl;
      for (auto values : iter->second) { 
        std::cout << "fixpipe_test 3.2 value = " << values << "  "; 
      }
      std::cout << std::endl;
    }
  }
}

}  // namespace fe
