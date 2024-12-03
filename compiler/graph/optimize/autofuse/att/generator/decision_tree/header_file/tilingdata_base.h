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
#ifndef ATT_TILING_DATA_BASE_H_
#define ATT_TILING_DATA_BASE_H_
#include <sstream>
#include <string>

namespace att {
static std::string GetTilingDataBase() {
  std::stringstream ss;
  ss << "#ifndef ATT_TILING_DATA_STUB_H_\n";
  ss << "#define ATT_TILING_DATA_STUB_H_\n";
  ss << "#include <memory>\n";
  ss << "#include <map>\n";
  ss << "#include <cstring>\n";
  ss << "\n";
  ss << "#define BEGIN_TILING_DATA_DEF(struct_name)         \\\n";
  ss << "class struct_name : public TilingDef {\n";
  ss << "\n";
  ss << "#define TILING_DATA_FIELD_DEF(type, field_name)    \\\n";
  ss << " public:                                           \\\n";
  ss << "  void set_##field_name(type field_name) {         \\\n";
  ss << "    this->field_name##_ = field_name;              \\\n";
  ss << "  }                                                \\\n";
  ss << "  type get_##field_name() const {                  \\\n";
  ss << "    return this->field_name##_;                    \\\n";
  ss << "  }                                                \\\n";
  ss << "  type field_name##_ = 0;\n";
  ss << "\n";
  ss << "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, field_name)  \\\n";
  ss << "  void set_##field_name(struct_type field_name) {         \\\n";
  ss << "    this->field_name##_ = field_name;              \\\n";
  ss << "  }                                                \\\n";
  ss << "  struct_type get_##field_name() const {                  \\\n";
  ss << "    return this->field_name##_;                    \\\n";
  ss << "  }                                                \\\n";
  ss << "  struct_type field_name##_;\n";
  ss << "\n";
  ss << "#define END_TILING_DATA_DEF };\n";
  ss << "\n";
  ss << "struct CharPtrCmp {\n";
  ss << "  bool operator()(const char *strLeft, const char *strRight) const\n";
  ss << "  {\n";
  ss << "    return strcmp(strLeft, strRight) < 0;\n";
  ss << "  }\n";
  ss << "};\n";
  ss << "\n";
  ss << "class TilingDef {};\n";
  ss << "\n";
  ss << "using TilingDataConstructor = std::shared_ptr<TilingDef> (*)();\n";
  ss << "\n";
  ss << "class CTilingDataClassFactory {\n";
  ss << "public:\n";
  ss << "  static CTilingDataClassFactory &GetInstance();\n";
  ss << "  void RegisterTilingData(const char *op_type, const TilingDataConstructor constructor);\n";
  ss << "  std::shared_ptr<TilingDef> CreateTilingDataInstance(const char *op_type);\n";
  ss << "\n";
  ss << "private:\n";
  ss << "  CTilingDataClassFactory() { };\n";
  ss << "  ~CTilingDataClassFactory() { };\n";
  ss << "  CTilingDataClassFactory(const CTilingDataClassFactory &);\n";
  ss << "  CTilingDataClassFactory &operator=(const CTilingDataClassFactory &);\n";
  ss << "  std::map<const char *, TilingDataConstructor, CharPtrCmp> instance_;\n";
  ss << "};\n";
  ss << "\n";
  ss << "#define REGISTER_TILING_DATA_CLASS(op_type, class_name)                                                       "
        "         \\\n";
  ss << "  class op_type##class_name##Helper {                                                                         "
        "         \\\n";
  ss << "   public:                                                                                                    "
        "         \\\n";
  ss << "    op_type##class_name##Helper() {}                                                                          "
        "                                        \\\n";
  ss << "    static std::shared_ptr<TilingDef> CreateTilingDataInstance() { return std::make_shared<class_name>(); }   "
        "         \\\n";
  ss << "  };                                                                                                          "
        "         \\\n";
  ss << "  static class_name g_##op_type##class_name##init;                                                            "
        "         \\\n";
  ss << "  static op_type##class_name##Helper g_tilingdata_##op_type##class_name##helper;\n";
  ss << "\n";
  ss << "#endif             \n";
  return ss.str();
}
static const std::string TILING_DATA_BASE = GetTilingDataBase();
}  // namespace att
#endif