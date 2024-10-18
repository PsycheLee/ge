/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
#ifndef ATT_TILING_DATA_STUB_H_
#define ATT_TILING_DATA_STUB_H_
#include <memory>
#include <map>
#include <cstring>

#define BEGIN_TILING_DATA_DEF(struct_name)         \
class struct_name : public TilingDef {

#define TILING_DATA_FIELD_DEF(type, field_name)    \
 public:                                           \
  void set_##field_name(type field_name) {         \
    this->field_name##_ = field_name;              \
  }                                                \
  type get_##field_name() const {                  \
    return this->field_name##_;                    \
  }                                                \
  type field_name##_ = 0;

#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, field_name)  \
  void set_##field_name(struct_type field_name) {         \
    this->field_name##_ = field_name;              \
  }                                                \
  struct_type get_##field_name() const {                  \
    return this->field_name##_;                    \
  }                                                \
  struct_type field_name##_;

#define END_TILING_DATA_DEF };

struct CharPtrCmp {
  bool operator()(const char *strLeft, const char *strRight) const
  {
    return strcmp(strLeft, strRight) < 0;
  }
};

class TilingDef {};

using TilingDataConstructor = std::shared_ptr<TilingDef> (*)();

class CTilingDataClassFactory {
public:
  static CTilingDataClassFactory &GetInstance();
  void RegisterTilingData(const char *op_type, const TilingDataConstructor constructor);
  std::shared_ptr<TilingDef> CreateTilingDataInstance(const char *op_type);

private:
  CTilingDataClassFactory() { };
  ~CTilingDataClassFactory() { };
  CTilingDataClassFactory(const CTilingDataClassFactory &);
  CTilingDataClassFactory &operator=(const CTilingDataClassFactory &);
  std::map<const char *, TilingDataConstructor, CharPtrCmp> instance_;
};

#define REGISTER_TILING_DATA_CLASS(op_type, class_name)                                                                \
  class op_type##class_name##Helper {                                                                                  \
   public:                                                                                                             \
    op_type##class_name##Helper() {}                                                                                                                  \
    static std::shared_ptr<TilingDef> CreateTilingDataInstance() { return std::make_shared<class_name>(); }            \
  };                                                                                                                   \
  static class_name g_##op_type##class_name##init;                                                                     \
  static op_type##class_name##Helper g_tilingdata_##op_type##class_name##helper;

#endif             