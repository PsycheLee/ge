#include "codegen_tiling_data.h"

#include <sstream>

codegen::TilingData::TilingData(const std::string& kernel_name, const std::string &class_name)
    : kernel_name(kernel_name), class_name(class_name) {}

const std::string codegen::TilingData::MacrosAndIncludes = {
  "#include <stdint.h>\n"
  "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
  "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
  "  type name; \\\n"
  "  inline void set_##name(type value) { name = value; } \\\n"
  "  inline type get_##name() { return name; }\n"
  "#define END_TILING_DATA_DEF };\n"
};

std::string codegen::TilingData::Generate(const std::vector<ascir::ImplGraph> &impl_graphs) {
    std::stringstream ss;

    ss << "#ifndef __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
    ss << "#define __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
    ss << MacrosAndIncludes;
    ss << std::endl;

    ss << this->ClassBegin() << std::endl;
    ss << "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);" << std::endl;
    ss << "  TILING_DATA_FIELD_DEF(uint32_t, corenum);" << std::endl;
    ss << "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);" << std::endl;  //TODO: SE确认传递硬件字段
    ss << "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);" << std::endl;
    ss << "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);" << std::endl;

    std::unordered_set<std::string> size_var_names;
    for (auto graph : impl_graphs) {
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
    ss << this->ClassEnd() << std::endl;
    ss << std::endl;
    ss << "#endif" << std::endl;

    return ss.str();
}

std::string codegen::TilingData::ClassBegin() {
  std::stringstream ss;
  ss << "BEGIN_TILING_DATA_DEF(" << this->kernel_name << this->class_name << ")";
  return ss.str();
}

std::string codegen::TilingData::DataFieldDefine(ascir::SizeVar &size) {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF(uint32_t, " << std::string(size.expr.Str().get()) << ");";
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
