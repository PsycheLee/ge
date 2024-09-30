/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "functional"
#include "map"
#include "checker.h"
#include "tiling_data.h"
#include "user_input_parser.h"
/* *
 * 本文件提供FlashAttention算子的TilingFunc执行的测试用例，由工具自动生成
 * */
using namespace att;
using TilingFunction = std::function<void(const uint32_t, optiling::graphTilingData &)>;
void graphTilingDataSettingFunc0B(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_B(axis_size);
}
void graphTilingDataSettingFunc0N(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_N(axis_size);
}
void graphTilingDataSettingFunc0G(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_G(axis_size);
}
void graphTilingDataSettingFunc0S1(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_S1(axis_size);
}
void graphTilingDataSettingFunc0S2(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_S2(axis_size);
}
void graphTilingDataSettingFunc0D(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_D(axis_size);
}
void graphTilingDataSettingFunc0BL(const uint32_t axis_size, optiling::graphTilingData &tiling_data) {
  tiling_data.set_BL(axis_size);
}
static std::map<std::string, TilingFunction> g_graph_tiling_data_setting_func = {
  {"0B", graphTilingDataSettingFunc0B},
  {"0N", graphTilingDataSettingFunc0N},
  {"0G", graphTilingDataSettingFunc0G},
  {"0S1", graphTilingDataSettingFunc0S1},
  {"0S2", graphTilingDataSettingFunc0S2},
  {"0D", graphTilingDataSettingFunc0D},
  {"0BL", graphTilingDataSettingFunc0BL}
};
TilingFunction GetgraphTilingDataSettingFunc(const uint32_t key, const std::string &axis_name) {
  const auto iter = g_graph_tiling_data_setting_func.find(std::to_string(key) + axis_name);
  if (iter == g_graph_tiling_data_setting_func.cend()) {
    return nullptr;
  }
  return iter->second;
}
int main(int32_t argc, char *argv[]) {
  ST_ASSERT_TRUE(argc == 2, "Get argc[%d] is invalid, valid range is 2.", argc);
  // get json name
  const std::string input_file = argv[1];
  ST_ASSERT_TRUE(UserInputParser::CheckInputValid(input_file), "Input file is invalid.");
  const auto &file_context = UserInputParser::ReadFileToString(input_file);
  UserInput user_input;
  ST_ASSERT_SUCCESS(UserInputParser::FromJson(file_context, user_input),
                     "Parser user input failed, input_file[%s], file_context[%s].", input_file.c_str(),                                file_context.c_str());
  for (const auto &input_shape : user_input.input_shapes) {
    if (input_shape.tiling_key == 0) {
      optiling::graphTilingData tiling_data;
      // TODO hardware info can be modified by user
      tiling_data.set_block_dim(48);
      tiling_data.set_ub_size(184 * 1024);
      tiling_data.set_hbm_size(180 * 1024 * 1024);
      for (const auto &axis : input_shape.axes) {
        const auto &axis_name = axis.first;
        const uint32_t axis_size = axis.second;
        const auto set_tiling_data = GetgraphTilingDataSettingFunc(input_shape.tiling_key, axis_name);
        if (set_tiling_data != nullptr) {
          set_tiling_data(axis_size, tiling_data);
        } else {
          ATTLOGE(FAILED, "Error:failed to get tiling data setting func, axis name[%s]", axis_name.c_str());
          return FAILED;
        }
      }
      if (optiling::GetTiling(tiling_data, input_shape.tiling_key)) {
        ATTLOGI("Get tiling info successfully, you can print some data what you want to see.");
        // TODO output can be modified by user
        ATTLOGI("Get tiling data info of tiling key[%u]", input_shape.tiling_key);
      } else {
        ATTLOGE(FAILED, "Error:failed to get tiling, tiling_key[%u]!", input_shape.tiling_key);
        return FAILED;
      }
    } else {
      ATTLOGE(-1, "Error:failed to get tiling key[%u]!", input_shape.tiling_key);
      return FAILED;
    }
  }
  return SUCCESS;
}
