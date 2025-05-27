#include "codegen_tiling_data.h"
#include <sstream>

#include "common_utils.h"

using namespace ascgen_utils;

codegen::TilingData::TilingData(const std::string &kernel, const std::string &name_class)
    : class_name(name_class), kernel_name(kernel){}

std::string codegen::TilingData::transposeApiTilingData = {
        "#ifndef AUTO_FUSE_DEVICE\n"
        "namespace optiling {\n"
        "struct ConfusionTransposeTiling {\n"
        "uint32_t param0;\n"
        "uint32_t param1;\n"
        "uint32_t param2;\n"
        "uint32_t param3;\n"
        "uint32_t param4;\n"
        "uint32_t param5;\n"
        "uint32_t param6;\n"
        "uint32_t param7;\n"
        "uint32_t param8;\n"
        "uint32_t param9;\n"
        "uint32_t param10;\n"
        "uint32_t param11;\n"
        "uint32_t param12;\n"
        "uint32_t param13;\n"
        "uint32_t param14;\n"
        "uint32_t param15;\n"
        "uint32_t param16;\n"
        "uint32_t param17;\n"
        "};\n"
        "};\n"
        "#endif\n"
};

std::string codegen::TilingData::macros_and_includes = {
    "#include <stdint.h>\n"
    "#ifdef AUTO_FUSE_DEVICE\n"
    "#include \"kernel_operator.h\"\n"
    "#endif\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; }\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"};

std::string codegen::TilingData::common_tiling_filed = {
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
  ss << macros_and_includes;
  ss << transposeApiTilingData;
  ss << std::endl;

  ss1 << this->ClassBegin(this->kernel_name, this->class_name) << std::endl;
  ss1 << common_tiling_filed << std::endl;

  uint64_t results_size = schedule_results.size();
  for (uint64_t i = 0; i < results_size; i++) {
    uint64_t group_size = schedule_results[i].schedule_groups.size();
    if (results_size == 1 && group_size == 1) {
      this->ProcessSingleGroup(schedule_results[i].schedule_groups[0], ss1);
      GELOGI("TilingCaseId:ProcessSingleGroup\n");
    } else {
      this->ProcessMultiGroup(i, schedule_results[i].schedule_groups, ss1, ss2);
      GELOGI("TilingCaseId:ProcessMultiGroup\n");
    }
  }
  ss1 << this->ClassEnd() << std::endl;
  ss1 << std::endl;

  ss << ss2.str();
  ss << ss1.str();

  ss << "#endif" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::ClassBegin(
  const std::string& begin_kernel_name, const std::string& begin_class_name) const {
  std::stringstream ss;
  ss << "BEGIN_TILING_DATA_DEF(" << begin_kernel_name << begin_class_name << ")";
  return ss.str();
}

std::string codegen::TilingData::DataFieldDefine(ascir::SizeVar &size) const {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF(uint32_t, " << std::string(size.expr.Str().get()) << ");";
  return ss.str();
}

std::string codegen::TilingData::StructDataFiledDefine(
  const std::string& type_name, const std::string& filed_name) const {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_STRUCT(" << type_name << ", " << filed_name << ");";
  return ss.str();
}

std::string codegen::TilingData::ClassEnd() const {
  std::stringstream ss;
  ss << "END_TILING_DATA_DEF;";
  return ss.str();
}

std::string codegen::TilingData::ClassRegister() {
  std::stringstream ss;
  ss << "REGISTER_TILING_DATA_CLASS(" << this->kernel_name << ", " << this->class_name << ")";
  return ss.str();
}

void codegen::TilingData::AddApiTilingData(const ge::AscGraph &graph, std::stringstream &ss, uint32_t tiling_case_id)
{
  for (const auto &node : graph.GetAllNodes()) {
    std::string device_type_name;
    std::string host_type_name;
    std::string field_name;
    if (ge::SUCCESS == GetApiTilingTypeName(node, device_type_name) && (ge::SUCCESS == GetApiTilingFieldName(node, field_name))) {
      host_type_name = "optiling::" + device_type_name;
      field_name = field_name + "_" + std::to_string(tiling_case_id);
      ss << "#ifndef AUTO_FUSE_DEVICE" << std::endl;
      ss << this->StructDataFiledDefine(host_type_name, field_name) << std::endl;
      ss << "#else" << std::endl;
      ss << this->StructDataFiledDefine(device_type_name, field_name) << std::endl;
      ss << "#endif" << std::endl;
    }
  }
}

void codegen::TilingData::ProcessSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss) {
  std::unordered_set<std::string> size_var_names;
  for (int i = 0; i < schedule_group.impl_graphs.size(); i++) {
    auto &graph = schedule_group.impl_graphs[i];
    for (auto size : graph.GetAllSizeVar()) {
      if (size->expr.IsConstExpr()) {
        continue;
      }
      if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
        ss << "  " << this->DataFieldDefine(*size) << std::endl;
        size_var_names.emplace(std::string(size->expr.Str().get()));
      }
    }
    AddApiTilingData(graph, ss, i);
    GELOGI("TilingCaseId:ProcessSingleGroup, tilingcaseNum:%d\n", schedule_group.impl_graphs.size());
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
    ss2 << common_tiling_filed << std::endl;
    for (uint32_t j = 0; j <  schedule_groups[i].impl_graphs.size(); j++) {
      auto &graph =  schedule_groups[i].impl_graphs[j];
      for (auto size : graph.GetAllSizeVar()) {
        if (size->expr.IsConstExpr()) {
          continue;
        }
        if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
          ss2 << "  " << this->DataFieldDefine(*size) << std::endl;
          size_var_names.emplace(std::string(size->expr.Str().get()));
        }
      }
      AddApiTilingData(graph, ss2 , j);
      GELOGI("TilingCaseId:ProcessMultiGroup, i_%d, i_num:%d, j_%d, j_num:%d\n", i, schedule_groups.size(), j, schedule_groups[i].impl_graphs.size());
    }
    ss2 << this->ClassEnd() << std::endl;
    ss2 << std::endl;
  }
  return;
}
