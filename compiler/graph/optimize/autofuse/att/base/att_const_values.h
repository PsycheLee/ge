/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_BASE_ATT_CONST_VALUE_H_
#define ATT_BASE_ATT_CONST_VALUE_H_
#include <string>
#include <cstdint>

namespace att {
const uint32_t kNumOne = 1u;
const uint32_t kNumTwo = 2u;
const size_t kBinaryOpFirstArgIdx = 0u;
const size_t kBinaryOpSecondArgIdx = 1u;
const std::string kNullStr = "";
const int32_t kMinusOne = -1;
const int32_t kConstOne = 1;
const int32_t kConstTwo = 2;
const size_t kSizeNumTwo = 2u;
const size_t kIndexOne = 1u;
const size_t kIndexTwo = 2u;
const int32_t kBaseTwo = 2;
const int32_t kMinDimLength = 1;

// options
const std::string kOutputFilePath = "output_file_path";
const std::string kTilingDataTypeName = "tiling_data_type_name";
const std::string kGenExtraInfo = "gen_extra_info";
const std::string kVariableReplace = "do_variable_replace";
const std::string kDumpDebugInfo = "dump_debug_info";
const std::string kGenTilingDataDef = "gen_tiling_data_def";
const std::string kWithTilingContext = "with_tiling_context";
const std::string kDefaultFilePath = "./";
const std::string kDefaultTilingDataTypeName = "TilingData";
const std::string kIsTrue = "1";
const std::string kIsFalse = "0";
const std::string kTilingFuncIdentify = "TilingFunc";
const std::string kDefaultTilingDataFileName = "tiling_data.h";
const std::string kDefaultTilingFuncFileName = "tiling_func.cpp";
const std::string kOpenDT = "open_dt";
const std::string kDTDebug = "dt_debug";
const std::string kHighPrecision = "high_precision";
const std::string kDurationLevelName = "duration_level";
const std::string kDurationLevelDefault = "0";
const std::string kSocVersion = "soc_version";
const std::string kRegisterNoDefault = "";
const std::string kGenConfigType = "solver_type";
const std::string kDTConfigPath = "dt_config_path";
const std::string kTilingScenarioType = "tiling_scenario";
const std::string kAttToolsScenario = "att_tools";
const std::string kAutofuseScenario = "cann_autofuse";
const std::string kGenConfigTypeDefault = "UNKNOWN";
}  // namespace att

#endif  // ATT_BASE_ATT_CONST_VALUE_H_