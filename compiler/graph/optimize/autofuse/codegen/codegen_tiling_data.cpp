/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "codegen_tiling_data.h"
#include <sstream>

#include "common_utils.h"

using namespace ascgen_utils;

codegen::TilingData::TilingData(const std::string &kernel_name, const std::string &class_name)
    : kernel_name(kernel_name), class_name(class_name) {}

std::string codegen::TilingData::kMacrosAndIncludes = {
    "#include <stdint.h>\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"};

std::string codegen::TilingData::kCommonTilingFiled = {
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);"};

std::string codegen::TilingData::Generate(const std::vector<ascir::ScheduleResult> &schedule_results) {
  std::stringstream ss;
  std::stringstream ss1;
  std::stringstream ss2;

  ss << "#ifndef __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << "#define __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << kMacrosAndIncludes;
  ss << std::endl;

  ss1 << this->ClassBegin(this->kernel_name, this->class_name) << std::endl;
  ss1 << kCommonTilingFiled << std::endl;

  uint64_t results_size = schedule_results.size();
  for (uint64_t i = 0; i < results_size; i++) {
    uint64_t group_size = schedule_results[i].schedule_groups.size();
    if (results_size == 1 && group_size == 1) {
      this->ProcessSingleGroup(schedule_results[i].schedule_groups[0], ss1);
    } else {
      this->ProcessMultiGroup(i, schedule_results[i].schedule_groups, ss1, ss2);
    }
  }
  ss1 << this->ClassEnd() << std::endl;
  ss1 << std::endl;

  ss << ss2.str();
  ss << ss1.str();

  ss << "#endif" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::ClassBegin(const std::string& kernel_name, const std::string& class_name) {
  std::stringstream ss;
  ss << "BEGIN_TILING_DATA_DEF(" << kernel_name << class_name << ")";
  return ss.str();
}

std::string codegen::TilingData::DataFieldDefine(ascir::SizeVar &size) {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF(uint32_t, " << std::string(size.expr.Str().get()) << ");";
  return ss.str();
}

std::string codegen::TilingData::StructDataFiledDefine(const std::string& type_name, const std::string& filed_name) {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_STRUCT(" << type_name << ", " << filed_name << ");";
  return ss.str();
}

std::string codegen::TilingData::ClassEnd() {
  std::stringstream ss;
  ss << "END_TILING_DATA_DEF;";
  return ss.str();
}

std::string codegen::TilingData::ClassRegister() {
  std::stringstream ss;
  ss << "REGISTER_TILING_DATA_CLASS(" << this->kernel_name << ", " << this->class_name << ")";
  return ss.str();
}

void codegen::TilingData::ProcessSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss) {
  std::unordered_set<std::string> size_var_names;
  for (auto graph : schedule_group.impl_graphs) {
    for (auto size : graph.GetAllSizeVar()) {
      if (size->expr.IsConstExpr()) {
        continue;
      }
      if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
        ss << "  " << this->DataFieldDefine(*size) << std::endl;
        size_var_names.emplace(std::string(size->expr.Str().get()));
      }
    }
  }
  return;
}

void codegen::TilingData::ProcessMultiGroup(uint64_t pos, const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                            std::stringstream &ss1, std::stringstream &ss2) {
  for (uint64_t i = 0; i < schedule_groups.size(); i++) {
    std::stringstream struct_name;
    struct_name << "ScheduleResult" << std::to_string(pos) << "G" << std::to_string(i);
    std::string filed_name = CamelToLowerSneak(struct_name.str() + this->class_name);
    ss1 << "  " << this->StructDataFiledDefine(struct_name.str() + this->class_name, filed_name) << std::endl;
    std::unordered_set<std::string> size_var_names;
    ss2 << this->ClassBegin(struct_name.str(), this->class_name) << std::endl;
    ss2 << kCommonTilingFiled << std::endl;
    for (auto graph : schedule_groups[i].impl_graphs) {
      for (auto size : graph.GetAllSizeVar()) {
        if (size->expr.IsConstExpr()) {
          continue;
        }
        if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
          ss2 << "  " << this->DataFieldDefine(*size) << std::endl;
          size_var_names.emplace(std::string(size->expr.Str().get()));
        }
      }
    }
    ss2 << this->ClassEnd() << std::endl;
    ss2 << std::endl;
  }
  return;
}