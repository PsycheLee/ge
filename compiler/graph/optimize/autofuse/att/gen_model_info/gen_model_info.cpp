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

#include "gen_model_info.h"
#include <fstream>
#include "common/util/mem_utils.h"
#include "expr_gen/generate_tiling_expr.h"
#include "tiling_data_gen/tiling_data_generator.h"
#include "parser/ascend_graph_parser.h"
#include "sketch_gen/sketch_gen.h"
#include "pass/pass_mgr.h"
#include "nlohmann/json.hpp"
#include "util/base_types_printer.h"
#include "util/duration.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "base/att_const_values.h"
#include "util/thread_local_context.h"
#include "gen_model_info/expr_gen/arg_list_reorder_manager.h"

namespace att {
constexpr uint32_t kPathMax = 4096U;
const std::string kFileSeperator = "/";
const std::string kModelInfoFileName = "model_info.json";
constexpr uint32_t kConstType = 1U;
constexpr uint32_t kVarType = 2U;
constexpr uint32_t kDefaultAlignValue = 1U;
const std::string kModelInfoFilePath = "./";

Status GenerateModelInfo(const ge::AscGraph &graph, ModelInfo &model_info, TuningSpacePtr &tuning_space,
                         const uint32_t tiling_case_id) {
  DURATION_GUARD(DurationType::DURATION_GEN_MODEL_INFO);
  model_info.tiling_case_id = tiling_case_id;
  // step1: get tuningspace from compute graph
  GE_ASSERT_NOTNULL(tuning_space, "Create tuning space failed.");
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  GE_ASSERT_SUCCESS(ascend_graph_parser.GraphParser(graph), "Get tuning space failed.");
  // step2: get basic expr constraint
  att::GenerateTilingExpr tiling_expr(tuning_space);
  GE_ASSERT_SUCCESS(tiling_expr.Generate(model_info), "Get basic expr constraint failed.");
#ifdef OPEN_ATT_CONFIG
  // step3: call passes to get configs
  ATTConfig att_config;
  std::vector<PassFunc> pass_funcs;
  ATTPassMgr::Instance().GetPassList(pass_funcs);
  for (auto &pass_func : pass_funcs) {
    GE_ASSERT_NOTNULL(pass_func, "Get pass func failed.");
    std::map<std::string, std::string> config_str;
    if (!pass_func(tuning_space, config_str)) {
      GELOGE(FAILED, "Run pass failed.");
      return FAILED;
    }
    for (auto &config : config_str) {
      GELOGD("Exe pass: config[%s], value[%s].", config.first.c_str(), config.second.c_str());
    }
    for (auto &config : config_str) {
      att_config.config_names.emplace_back(config.first);
      att_config.config_value.insert(config);
    }
  }
  GELOGD("Exe passes success.");
#endif
  return SUCCESS;
}

Status CheckKeyValid(const std::vector<ge::AscGraph> &graph_list) {
  if (graph_list.size() > 0) {
    bool set_key = (graph_list[0].GetTilingKey() >= 0);
    for (auto &graph : graph_list) {
      if (set_key != (graph.GetTilingKey() >= 0)) {
        GELOGE(FAILED,
                "If the user has set tiling_case_id for a graph, the tiling_case_id of all graphs must be set.");
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status GenerateModelInfo(const std::vector<ge::AscGraph> &graph_list, std::vector<ModelInfo> &model_info_list) {
  if (CheckKeyValid(graph_list) != SUCCESS) {
    return FAILED;
  }
  uint32_t tiling_key = 0U;
  for (auto &graph : graph_list) {
    tiling_key = graph.GetTilingKey() >= 0 ? graph.GetTilingKey() : tiling_key;
    ModelInfo model_info;
    TuningSpacePtr tuning_space = ge::MakeShared<TuningSpace>();
    GE_ASSERT_NOTNULL(tuning_space, "Make tuning space failed.");
    GE_ASSERT_SUCCESS(GenerateModelInfo(graph, model_info, tuning_space, tiling_key), "General model info failed.");
    model_info_list.emplace_back(model_info);
    tiling_key++;
  }
  if (model_info_list.empty()) {
    GELOGE(FAILED, "No graph need convert.");
    return FAILED;
  }
  return SUCCESS;
}

void to_json(nlohmann::json &j, const SymInfoPtr &arg) {
  if (arg == nullptr) {
    GELOGW("sym info null.");
    return;
  }
  auto type = 0U;
  uint32_t const_value = 0U;
  auto const_arg = std::dynamic_pointer_cast<SymConstInfo>(arg);
  if (const_arg != nullptr) {
    type = kConstType;
    const_value = const_arg->const_value;
  }

  uint32_t align = kDefaultAlignValue;
  std::vector<HardwareDef> related_scope;
  Expr max_value = ge::sym::kSymbolZero;
  auto var_arg = std::dynamic_pointer_cast<SymVarInfo>(arg);
  std::pair<int64_t, int64_t> value_range;
  std::string symbol_expr;
  if (var_arg != nullptr) {
    type = kVarType;
    max_value = var_arg->max_value;
    related_scope = var_arg->related_scope;
    align = var_arg->align;
    value_range = var_arg->value_range;
    symbol_expr = (!IsValid(arg->symbol_expr)) ? "" : Str(arg->symbol_expr);
  }
  const std::string max_value_str = (!IsValid(max_value)) ? "null" : Str(max_value);
  j = nlohmann::json{
      {"type", (type == kConstType) ? "const" : "var"},
      {"symbol_expr", symbol_expr},
      {"const_value", const_value},
      {"expr_max_value", max_value_str},
      {"related_scope", related_scope},
      {"align", align},
      {"min_value", value_range.first},
      {"max_value", value_range.second},
  };
}

void to_json(nlohmann::json &j, const std::shared_ptr<AttAxis> &arg) {
  if (arg == nullptr) {
    GELOGW("axis att info null.");
    return;
  }
  std::string orig_axis;
  for (auto axis : arg->orig_axis) {
    orig_axis += axis->name;
    orig_axis += ",";
  }
  std::string from_axis;
  for (auto axis : arg->from_axis) {
    from_axis += axis->name;
    from_axis += ",";
  }
  j = nlohmann::json{
      {"name", arg->name},
      {"axis_pos", arg->axis_pos},
      {"bind_multicore", arg->bind_multicore},
      {"is_last", arg->is_last},
      {"is_node_innerest_dim", arg->is_node_innerest_dim},
      {"size", arg->size},
      {"orig_axis", orig_axis},
      {"from_axis", from_axis},
  };
}

#ifdef OPEN_SPARSE
void to_json(nlohmann::json &j, const SparseArg &arg) {
  j = nlohmann::json{
      {"name", arg.name},
      {"sparse_type", arg.sparse_group.sparse_type},
      {"group_id", arg.sparse_group.group_id},
      {"sparse_idx", arg.sparse_group.sparse_idx},
      {"token", arg.sparse_group.token},
      {"basic", arg.basic},
  };
}
#endif

#ifdef OPEN_ATT_CONFIG
void to_json(nlohmann::json &j, const ATTConfig &info) {
  j = nlohmann::json{
      {"config_inputs", info.config_names},
      {"align_config", info.config_value},
  };
}
#endif

void to_json(nlohmann::json &j, const HardwareDef &type) {
  j = nlohmann::json{
      {HardwareType2Str.at(type)},
  };
}

void to_json(nlohmann::json &j, const AxisPosition &type) {
  j = nlohmann::json{
      {AxisType2Str.at(type)},
  };
}

void to_json(nlohmann::json &j, const PipeType &type) {
  j = nlohmann::json{
      {PipeType2Str.at(type)},
  };
}

void to_json(nlohmann::json &j, const ModelInfo &info) {
  j = nlohmann::json{
      {"tiling_case_id", info.tiling_case_id},
      {"hardware_cons", info.hardware_cons},
      {"eq_exprs", info.eq_exprs},
      {"leq_exprs", info.leq_exprs},
      {"objects", info.objects},
      {"arg_list", info.arg_list},
#ifdef OPEN_SPARSE
      {"sparse_args", info.sparse_args},
      {"sparse_args_name", info.sparse_args_name},
#endif
  };
}

std::string RealPath(const std::string &path) {
  std::string res;
  // PATH MAX is the system macro, indicate the maximum length for file path
  char resolved_path[kPathMax] = {0x00};

  // path not exists or not allowed to read, return nullptr
  // path exists and readable, return the resoved path
  if (realpath(path.c_str(), resolved_path) != nullptr) {
    res = resolved_path;
  } else {
    GELOGW("Path %s is not exist.", path.c_str());
  }

  return res;
}

std::string GetRealPath(const std::string &path) {
  if (path.empty() || (path.size() >= kPathMax)) {
    GELOGW("Path is size[%zu] exception.", path.size());
    return "";
  }
  std::string root_path = RealPath(path);
  if (root_path.empty()) {
    GELOGW("Invalid path: %s", path.c_str());
    return "";
  }
  if (!kFileSeperator.empty() && (root_path[root_path.size() - 1U] != kFileSeperator.back())) {
    root_path += kFileSeperator;
  }

  return root_path;
}

void DumpModelInfo(const std::vector<ModelInfo> &model_info_list, std::string dump_dir = "") {
  nlohmann::json j = nlohmann::json{
      {"model_info", model_info_list},
  };
  std::ofstream file_stream;
  std::string model_file = kModelInfoFileName;
  std::string output_path = dump_dir;
  if (output_path.empty()) {
    output_path = kModelInfoFilePath;
  }
  model_file = GetRealPath(output_path) + model_file;
  file_stream.open(model_file, std::ios::out | std::ios::trunc);
  if (file_stream.is_open()) {
    file_stream << j.dump();
    file_stream.close();
  }
}

Status GenerateModelInfo(const std::vector<ge::AscGraph> &graph_list, std::vector<ModelInfo> &model_info_list,
                         const std::map<std::string, std::string> &options) {
  if (CheckKeyValid(graph_list) != SUCCESS) {
    return FAILED;
  }
  uint32_t tiling_key = 0U;
  for (auto &graph : graph_list) {
    tiling_key = graph.GetTilingKey() >= 0 ? graph.GetTilingKey() : tiling_key;
    ModelInfo model_info;
    model_info.tiling_case_id = tiling_key;
    TuningSpacePtr tuning_space = ge::MakeShared<TuningSpace>();
    GE_ASSERT_NOTNULL(tuning_space, "Make tuning space failed.");
    GetThreadLocalContext().SetOption(options);
    GE_ASSERT_SUCCESS(GenerateModelInfo(graph, model_info, tuning_space, tiling_key), "General model info failed.");
    if (options.find(kGenConfigType) != options.end() && (options.at(kGenConfigType) == "AxesReorder")) {
      ArgListReorderManager(tuning_space).ReorderArgList(model_info.arg_list);
    }
    if (options.find(kDumpDebugInfo) != options.end()) {
      SketchGenerator sketch_gen(graph, tuning_space);
      std::string sketch;
      std::string sketch_file_name = "sketch_" + std::to_string(tiling_key);
      GE_ASSERT_SUCCESS(sketch_gen.GenSketch(sketch, options.at(kDumpDebugInfo).back() == '/'
                                                          ? options.at(kDumpDebugInfo) + sketch_file_name
                                                          : options.at(kDumpDebugInfo) + "/" + sketch_file_name),
                         "Generate sketch failed.");
    }
    if ((options.find(kGenExtraInfo)) != options.end() && (options.at(kGenExtraInfo) == kIsTrue)) {
      GE_ASSERT_SUCCESS(GetApiTilingInfo(graph, options.at(kTilingDataTypeName), tiling_key),
                         "Generate api tiling info failed.");
    }
    model_info_list.emplace_back(model_info);
    tiling_key++;
  }
  if (model_info_list.empty()) {
    GELOGE(FAILED, "No graph need convert.");
    return FAILED;
  }
  if (options.find(kDumpDebugInfo) != options.end()) {
    DumpModelInfo(model_info_list, options.at(kDumpDebugInfo).back() == '/' ? options.at(kDumpDebugInfo)
                                                                            : options.at(kDumpDebugInfo) + "/");
  }
  return SUCCESS;
}

Status MakeJsonIner(const std::vector<ModelInfo> &model_info_list, std::string &json_info) {
  nlohmann::json j = nlohmann::json{
      {"model_info", model_info_list},
  };
  json_info = j.dump();
  DumpModelInfo(model_info_list);
  return SUCCESS;
}

Status MakeJson(std::vector<ModelInfo> &model_info_list, std::string &json_info) {
  GE_ASSERT_SUCCESS(MakeJsonIner(model_info_list, json_info), "Make json failed.");
  return SUCCESS;
}

Status MakeJson(ModelInfo &model_info, std::string &json_info) {
  std::vector<ModelInfo> model_info_list;
  model_info_list.push_back(model_info);
  GE_ASSERT_SUCCESS(MakeJson(model_info_list, json_info), "Make json failed.");
  return SUCCESS;
}

}  // namespace att
