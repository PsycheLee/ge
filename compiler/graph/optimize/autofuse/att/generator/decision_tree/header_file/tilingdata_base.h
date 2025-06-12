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
inline std::string GenBeginDef() {
  std::string strs = "";
  strs += "#define BEGIN_TILING_DATA_DEF(struct_name)         \\\n";
  strs += "class struct_name : public TilingDef {\n";
  strs += "\n";
  return strs;
}

inline std::string GenFieldDef() {
  std::string strs = "";
  strs += "#define TILING_DATA_FIELD_DEF(type, field_name)    \\\n";
  strs += " public:                                           \\\n";
  strs += "  void set_##field_name(type field_name) {         \\\n";
  strs += "    this->field_name##_ = field_name;              \\\n";
  strs += "  }                                                \\\n";
  strs += "  type get_##field_name() const {                  \\\n";
  strs += "    return this->field_name##_;                    \\\n";
  strs += "  }                                                \\\n";
  strs += "  type* get_addr_##field_name() {                  \\\n";
  strs += "    return &this->field_name##_;                   \\\n";
  strs += "  }                                                \\\n";
  strs += "  type field_name##_ = 0;\n";
  strs += "\n";
  return strs;
}

inline std::string GenStructDef() {
  std::string strs = "";
  strs += "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, field_name)  \\\n";
  strs += "  void set_##field_name(struct_type field_name) {         \\\n";
  strs += "    this->field_name##_ = field_name;              \\\n";
  strs += "  }                                                \\\n";
  strs += "  struct_type get_##field_name() const {                  \\\n";
  strs += "    return this->field_name##_;                    \\\n";
  strs += "  }                                                \\\n";
  strs += "  struct_type field_name##_;\n";
  strs += "\n";
  return strs;
}

inline std::string GenCharPtrCmp() {
  std::string strs = "";
  strs += "struct CharPtrCmp {\n";
  strs += "  bool operator()(const char *strLeft, const char *strRight) const\n";
  strs += "  {\n";
  strs += "    return strcmp(strLeft, strRight) < 0;\n";
  strs += "  }\n";
  strs += "};\n";
  strs += "\n";
  return strs;
}

inline std::string GenTilingDef() {
  std::string strs = "";
  strs += "class TilingDef {};\n";
  strs += "\n";
  strs += "using TilingDataConstructor = std::shared_ptr<TilingDef> (*)();\n";
  strs += "\n";
  strs += "class CTilingDataClassFactory {\n";
  strs += "public:\n";
  strs += "  static CTilingDataClassFactory &GetInstance();\n";
  strs += "  void RegisterTilingData(const char *op_type, const TilingDataConstructor constructor);\n";
  strs += "  std::shared_ptr<TilingDef> CreateTilingDataInstance(const char *op_type);\n";
  strs += "\n";
  strs += "private:\n";
  strs += "  CTilingDataClassFactory() { };\n";
  strs += "  ~CTilingDataClassFactory() { };\n";
  strs += "  CTilingDataClassFactory(const CTilingDataClassFactory &);\n";
  strs += "  CTilingDataClassFactory &operator=(const CTilingDataClassFactory &);\n";
  strs += "  std::map<const char *, TilingDataConstructor, CharPtrCmp> instance_;\n";
  strs += "};\n";
  strs += "\n";
  return strs;
}

inline std::string GetTilingDataBase() {
  std::string strs = "";
  strs += "#ifndef ATT_TILING_DATA_STUB_H_\n";
  strs += "#define ATT_TILING_DATA_STUB_H_\n";
  strs += "#include <memory>\n";
  strs += "#include <map>\n";
  strs += "#include <cstring>\n";
  strs += "\n";
  strs += GenBeginDef();
  strs += GenFieldDef();
  strs += GenStructDef();
  strs += "#define END_TILING_DATA_DEF };\n";
  strs += "\n";
  strs += GenCharPtrCmp();
  strs += GenTilingDef();
  strs +=  "#define REGISTER_TILING_DATA_CLASS(op_type, class_name)                                                       "
        "         \\\n";
  strs +=  "  class op_type##class_name##Helper {                                                                         "
        "         \\\n";
  strs +=  "   public:                                                                                                    "
        "         \\\n";
  strs +=  "    op_type##class_name##Helper() {}                                                                          "
        "                                        \\\n";
  strs +=  "    static std::shared_ptr<TilingDef> CreateTilingDataInstance() { return std::make_shared<class_name>(); }   "
        "         \\\n";
  strs +=  "  };                                                                                                          "
        "         \\\n";
  strs +=  "  static class_name g_##op_type##class_name##init;                                                            "
        "         \\\n";
  strs +=  "  static op_type##class_name##Helper g_tilingdata_##op_type##class_name##helper;\n";
  strs +=  "\n";
  strs +=  "#endif             \n";
  return strs;
}
inline const std::string TILING_DATA_BASE = GetTilingDataBase();
}  // namespace att
#endif