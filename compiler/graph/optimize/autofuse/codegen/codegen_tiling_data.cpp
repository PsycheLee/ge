#include "codegen_tiling_data.h"
#include <sstream>

#include "common_utils.h"
#include "common/ge_common/debug/log.h"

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

std::string codegen::TilingData::macros_and_includes = { // 不却分是否const
    "#include <stdint.h>\n"
    "#ifdef AUTO_FUSE_DEVICE\n"
    "#include \"kernel_operator.h\"\n"
    "#endif\n"
    "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() { return name; } \\\n"
    "  inline type* get_addr_##name() {return &name;}\n"
    "#define END_TILING_DATA_DEF };\n"
    "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"};

std::string codegen::TilingData::common_tiling_filed = { // 非const模式
    "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
    "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);"};

std::string codegen::TilingData::GenGenTlingDataFieldConstDefFunc(std::string &field_name) {
  std::stringstream ss;
  std::string complete_fields = GenTingDataField(field_name);
  ss << "std::string " << GetNameOfGenTlingDataFieldConstDefFunc(field_name) << "() {" << std::endl;
  // 比如：uint32_t block_dim
  std::string  name_v = field_name + "_v";
  ss << "  uint32_t " << name_v << " = " << complete_fields << ";" << std::endl;
  ss << "  std::string f_name = \"" << field_name << "\";" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << \"const uint32_t \";" << std::endl;
  ss << "  ss_mid << f_name << \" = \" << std::to_string(" << name_v << ") << \";\" << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" <<  std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GenGenTlingDataFieldConstValueFunc(std::string &field_name) {
  std::stringstream ss;
  std::string complete_fields = GenTingDataField(field_name);
  ss << "std::string " << GetNameOfGenTlingDataFieldConstDefFunc(field_name) << "() {" << std::endl;
  // 比如：uint32_t block_dim
  ss << "  uint32_t name_v = " << complete_fields << ";" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << std::to_string(name_v) << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" <<  std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GetCommonTilingField(bool is_group,
                                                      const ascir::FusedScheduledResult& fused_schedule_result) {
  std::stringstream ss;
  if (!const_mode_) {
    // 非const模式
    ss << common_tiling_filed << std::endl;
    if (is_group || ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) &&
        (fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1) &&
        (fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1))) {
      ss << "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);";
      return ss.str();
    }
    for (int i = 0;i < fused_schedule_result.node_idx_to_scheduled_results.size();i++){
      ss << "  TILING_DATA_FIELD_DEF(uint32_t, " << "graph" << std::to_string(i) << "_tiling_key);";
      if (i < (fused_schedule_result.node_idx_to_scheduled_results.size() - 1U)) {
        ss << std::endl;
      }
    }
    return ss.str();
  }

  // const模式
  std::vector<std::string> common_tiling_fileds = {"block_dim", "corenum", "ub_size", "hbm_size"};
  if (is_group || ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) &&
        (fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1) &&
        (fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1))) {
    common_tiling_fileds.push_back("tiling_key");
  } else {
    for (int i = 0;i < fused_schedule_result.node_idx_to_scheduled_results.size();i++){
      common_tiling_fileds.push_back("graph" + std::to_string(i) + "_tiling_key");
    }
  }
  uint32_t idx = 0U;
  for (auto &field : common_tiling_fileds) {
    pre_func_ss << GenGenTlingDataFieldConstDefFunc(field) << std::endl;
    std::string field_func_str = GetNameOfGenTlingDataFieldConstDefFunc(field);
    std::string field_def = field_func_str + "_def";
    pre_var_ss << "  std::string " << field_def << " = " << field_func_str << "();" << std::endl;
    ss << "  " << field_def;
    // 最后一个不加换行，在外面加换行
    if (idx < (common_tiling_fileds.size() - 1U)) {
      ss << std::endl;
    }
    field_var_defs_.push_back(field_def);
    idx++;
  }

  return ss.str();
}

std::string codegen::TilingData::pgo_perf_struct = {
    "struct AutofuseTilingDataPerf {\n"
    "  AutofuseTilingData tiling_data;\n"
    "  double best_perf;\n"
    "};\n"};

std::string codegen::TilingData::Generate(const ascir::FusedScheduledResult& fused_schedule_result) {
  std::stringstream ss;
  std::stringstream ss1;    // ss1 是最外层的tilingData结构体定义
  std::stringstream ss2;    // ss1 是最内层的子tilingData结构体定义

  ss << "#ifndef __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << "#define __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << macros_and_includes;
  ss << transposeApiTilingData;
  ss << std::endl;

  ss1 << this->ClassBegin(this->kernel_name, this->class_name) << std::endl;
  ss1 << GetCommonTilingField(false, fused_schedule_result) << std::endl;

  if ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) &&
      (fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1) &&
      (fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1)) {
    this->ProcessSingleGroup(fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0], ss1);
    GELOGI("TilingCaseId:ProcessSingleGroup\n");
  } else {
    for (size_t i = 0;i < fused_schedule_result.node_idx_to_scheduled_results.size();i++) {
      auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[i];
      uint64_t results_size = scheduled_results.size();
      for (uint64_t j = 0; j < results_size; j++) {
        uint64_t group_size = scheduled_results[j].schedule_groups.size();
        this->ProcessMultiGroup(j, i, scheduled_results[j].schedule_groups, ss1, ss2);
        GELOGI("TilingCaseId:ProcessMultiGroup\n");
      }
    }
  }

  ss1 << this->ClassEnd() << std::endl;
  ss1 << std::endl;

  ss << ss2.str();
  ss << ss1.str();

  std::string input_type = this->kernel_name + this->class_name;
  if(input_type != "AutofuseTilingData") {
    ss << "using AutofuseTilingData = " << input_type << ";" << std::endl;
  }
  ss << pgo_perf_struct;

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

std::string codegen::TilingData::DataFieldConstDefine(ascir::SizeVar &size) {
  std::stringstream ss;

  std::string field = std::string(size.expr.Str().get());
  pre_func_ss << GenGenTlingDataFieldConstDefFunc(field) << std::endl;
  std::string field_func_str = GetNameOfGenTlingDataFieldConstDefFunc(field);
  std::string field_def = field_func_str + "_def";
  pre_var_ss << "  std::string " << field_def << " = " << field_func_str << "();" << std::endl;
  ss << field_def;
  field_var_defs_.push_back(field_def);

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


std::string codegen::TilingData::ConstApiTilingDataFiledDefine(std::string &type_name, std::string &field_name,
                                                               const ascir::NodeView& node) {
  if (node->GetType() != "Transpose") {
    GELOGE(ge::FAILED, "not supported const api tilingdata node type:%s.", node->GetType().c_str());
    return "";
  }

  std::stringstream ss;
  // transpose api tiling data包含的字段：
  // param0, param1, param2, ... param17
  std::vector<std::string>  params = {"param_1", "param_2", "param_3", "param_4", "param_5", "param_6", "param_7",
    "param_8", "param_9", "param_10", "param_11", "param_12", "param_13", "param_14", "param_15", "param_16",
    "param_17"};

  bool is_first = true;
  for (auto &param : params) {
    pre_func_ss << GenGenTlingDataFieldConstValueFunc(param) << std::endl;

    std::string param_func_str = GetNameOfGenTlingDataFieldConstDefFunc(param);
    std::string param_def = param_func_str + "_field_def";
    pre_var_ss << "  std::string " << param_def << " = " << param_func_str << "();" << std::endl;
    field_var_defs_.push_back(param_def);

    if (is_first) {
      ss << "const " << type_name << " " << field_name << " = {"
      << param_def;
      is_first = false;
    } else {
      ss << ", " << param_def;
    }
  }

  ss << "};" << std::endl;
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
      const_tiling_data_field.push_back(field_name);

      if (const_mode_) {
        std::string host_api_tiling_data_def = this->ConstApiTilingDataFiledDefine(device_type_name, field_name, node);
        ss << "  " << host_api_tiling_data_def << std::endl;
      } else {
        ss << "  #ifndef AUTO_FUSE_DEVICE" << std::endl;
        std::string host_api_tiling_data_def = this->StructDataFiledDefine(host_type_name, field_name);
        ss << "  " << host_api_tiling_data_def << std::endl;
        ss << "  #else" << std::endl;
        std::string dev_api_tiling_data_def = this->StructDataFiledDefine(device_type_name, field_name);
        ss << "  " << dev_api_tiling_data_def << std::endl;
        ss << "  #endif" << std::endl;
        }
      ConstTilingDataFieldPopBack();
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
        std::string field_def = const_mode_ ? this->DataFieldConstDefine(*size) : this->DataFieldDefine(*size);
        ss << "  " << field_def << std::endl;
        size_var_names.emplace(std::string(size->expr.Str().get()));
      }
    }
    AddApiTilingData(graph, ss, i);
    GELOGI("TilingCaseId:ProcessSingleGroup, tilingcaseNum:%d\n", schedule_group.impl_graphs.size());
  }
  return;
}

void codegen::TilingData::ProcessMultiGroup(uint64_t pos, const int graph_id,
                                            const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                            std::stringstream &ss1, std::stringstream &ss2) {
  for (uint64_t i = 0; i < schedule_groups.size(); i++) {
    std::stringstream struct_name;
    struct_name << "AscGraph" << std::to_string(graph_id) << "Schedule";
    std::stringstream struct_name_tail;
    struct_name_tail << "Result" << std::to_string(pos) << "G" << std::to_string(i);
    struct_name << struct_name_tail.str();
    std::string filed_name = "graph" + std::to_string(graph_id) + "_" + CamelToLowerSneak(struct_name_tail.str() + this->class_name);
    ss1 << "  " << this->StructDataFiledDefine(struct_name.str() + this->class_name, filed_name) << std::endl;
    const_tiling_data_field.push_back(filed_name);
    std::unordered_set<std::string> size_var_names;
    ss2 << this->ClassBegin(struct_name.str(), this->class_name) << std::endl;
    ss2 << GetCommonTilingField(true, ascir::FusedScheduledResult()) << std::endl;

    for (uint32_t j = 0; j <  schedule_groups[i].impl_graphs.size(); j++) {
      auto &graph =  schedule_groups[i].impl_graphs[j];
      for (auto size : graph.GetAllSizeVar()) {
        if (size->expr.IsConstExpr()) {
          continue;
        }
        if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
          std::string field_def = const_mode_ ? this->DataFieldConstDefine(*size) : this->DataFieldDefine(*size);
          ss2 << "  " << field_def << std::endl;
          size_var_names.emplace(std::string(size->expr.Str().get()));
        }
      }
      AddApiTilingData(graph, ss2 , j);
      GELOGI("TilingCaseId:ProcessMultiGroup, i_%d, i_num:%d, j_%d, j_num:%d\n", i, schedule_groups.size(), j, schedule_groups[i].impl_graphs.size());
    }
    ss2 << this->ClassEnd() << std::endl;
    ConstTilingDataFieldPopBack();
    ss2 << std::endl;
  }
  return;
}

std::string codegen::TilingData::GenStringReplaceFunc() {
  std::stringstream ss;
  ss << "void replaceSubstring(std::string& ori_str, ";
  ss << "const std::string& old_sub_str, ";
  ss << "const std::string& new_sub_str) {" << std::endl;
  ss << "  size_t pos = ori_str.find(old_sub_str);" << std::endl;
  ss << "  if (pos != std::string::npos) {" << std::endl;
  ss << "    ori_str.replace(pos, old_sub_str.length(), new_sub_str);" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GenConstGenResultReplace() {
  std::stringstream ss;

  for (auto &field_var : field_var_defs_) {
    ss << "  replaceSubstring(tiling_data_const_gen_result, \"" << field_var << "\","  << field_var << ");" << std::endl;
  }

  return ss.str();
}

void codegen::TilingData::ConstTilingDataFieldPopBack() {
  if (const_tiling_data_field.size() > 0) {
    const_tiling_data_field.pop_back();
  } else {
    // todo: tilingData的生成过程中遇错终止, 此处是内部逻辑错误，先打印一条Error日志
    GELOGE(ge::FAILED, "The const_tiling_data_field is empty.");
  }
}

// GenerateConst生成的信息放在tiling func .cpp中
std::string codegen::TilingData::GenerateConst(const ascir::FusedScheduledResult& fused_schedule_result) {
  if (!IsStaticSchedResult(fused_schedule_result)) {
    return "";
  }

  const_mode_ = true;
  // 生成GenConstTilingData, GenConstTilingData实现对tilingfunc的调用得到的tilingData为初值，初始化生成的常量TilingData
  std::stringstream ss;
  std::stringstream global_pre_def_ss;
  std::stringstream const_gen_ss;

  global_pre_def_ss << "std::string tiling_data_const_gen_result;" << std::endl;
  std::string tiling_data_struct_name = "TilingDataValue";
  const_tiling_data_field.push_back(tiling_data_struct_name);
  global_pre_def_ss << "AutofuseTilingData " << tiling_data_struct_name << ";" << std::endl << std::endl;;
  global_pre_def_ss << GenStringReplaceFunc() << std::endl;  // 生成一个字符串替换接口

  const_gen_ss << "extern \"C\" const char* GenConstTilingData(char* config_file) {" << std::endl;
  const_gen_ss << "  uint32_t workspace_size;" << std::endl;
  const_gen_ss << "  uint32_t block_dim;" << std::endl;
  const_gen_ss << "  (void)PgoAutofuseTiling(config_file, &" << tiling_data_struct_name << ", &workspace_size, &block_dim, nullptr);" << std::endl;

  std::string g_str = Generate(fused_schedule_result);
  global_pre_def_ss << pre_func_ss.str() << std::endl;   // 一些前置函数定义放在前面,

  const_gen_ss << pre_var_ss.str() << std::endl;     // 前置函数的调用，生成"const声明"放在这里
  const_gen_ss << "  tiling_data_const_gen_result = R\"(" << g_str << ")\";" << std::endl;
  const_gen_ss << GenConstGenResultReplace() << std::endl;
  const_gen_ss << "  return tiling_data_const_gen_result.c_str();" << std::endl;
  const_gen_ss << "}" << std::endl;
  ConstTilingDataFieldPopBack();

  ss << global_pre_def_ss.str();
  ss << const_gen_ss.str() << std::endl;

  const_mode_ = false;
  return ss.str();
}

std::string codegen::TilingData::GenTingDataField(std::string field_name) {
  if (!const_mode_) {
    return "";
  }

  std::stringstream ss;
  for (auto &field : const_tiling_data_field) {
    ss << field << ".";
  }
  ss << field_name;

  return ss.str();
}

std::string codegen::TilingData::GetNameOfGenTlingDataFieldConstDefFunc(std::string field_name) {
  if (!const_mode_) {
    return "";
  }

  std::stringstream ss;
  ss << "Gen";
  for (auto &field : const_tiling_data_field) {
    ss << field << "_";
  }
  ss << field_name << "_field_DeclareFunc";

  return ss.str();
}