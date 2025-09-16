/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_UTILS_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_UTILS_H_

#include "utils.h"
#include "cpp_generator.h"
#include <sstream>
#include <unordered_map>
#include <string>
#include <vector>

namespace ge {
namespace es {

// ==================== 常量定义 ====================

namespace PyGenConstants {
// 字符串常量
constexpr const char *kPythonGeneratorName = "Python generator";
constexpr const char *kCommentStart = "\"\"\"";
constexpr const char *kCommentLinePrefix = " # ";
constexpr const char *kCommentEnd = "\"\"\"";
constexpr const char *kOutputSuffix = "Output";
constexpr const char *kCtypesPrefix = "C";
constexpr const char *kPerOpFilePrefix = "es_";
constexpr const char *kPerOpFileSuffix = ".py";

// 类型相关常量
constexpr const char *kTensorHolderType = "TensorHolder";
constexpr const char *kTensorHolderPtrType = "EsbTensorPtr";
constexpr const char *kGraphBuilderType = "GraphBuilder";
constexpr const char *kGraphBuilderPtrType = "EsbGraphPtr";
constexpr const char *kCtypesVoidPtr = "ctypes.c_void_p";
constexpr const char *kCtypesInt64 = "ctypes.c_int64";
constexpr const char *kCtypesCharP = "ctypes.c_char_p";
constexpr const char *kCtypesFloat = "ctypes.c_float";
constexpr const char *kCtypesBool = "ctypes.c_bool";
constexpr const char *kCtypesInt = "ctypes.c_int";

// 字符串处理常量
constexpr const char *kTrueValue = "true";
constexpr const char *kFalseValue = "false";
constexpr const char *kPythonTrue = "True";
constexpr const char *kPythonFalse = "False";
constexpr const char *kEmptyList = "[]";
constexpr const char *kNoneValue = "None";
constexpr const char *kDataTypePrefix = "DataType.";
constexpr const char *kUtf8Encoding = "utf-8";

// 数值常量
constexpr size_t kGePrefixLength = 4;  // ge::
constexpr size_t kTrueLength = 4;
constexpr size_t kFalseLength = 5;
}  // namespace PyGenConstants

// ==================== 类型映射结构 ====================

struct PythonTypeMapping {
  std::string ctypes_type;
  std::string type_annotation;
  std::string type_description;
};

class PythonTypeMapper {
 public:
  static const PythonTypeMapping &GetTypeMapping(const std::string &av_type) {
    static const std::unordered_map<std::string, PythonTypeMapping> type_map = {
        {"VT_INT", {PyGenConstants::kCtypesInt64, "int", "int value"}},
        {"VT_FLOAT", {PyGenConstants::kCtypesFloat, "float", "float value"}},
        {"VT_STRING", {PyGenConstants::kCtypesCharP, "str", "string"}},
        {"VT_BOOL", {PyGenConstants::kCtypesBool, "bool", "boolean value"}},
        {"VT_DATA_TYPE", {PyGenConstants::kCtypesInt, "DataType", "DataType enum"}},
        {"VT_LIST_INT", {PyGenConstants::kCtypesInt64, "List[int]", "list of integers"}},
        {"VT_LIST_FLOAT", {PyGenConstants::kCtypesFloat, "List[float]", "list of floats"}},
        {"VT_LIST_BOOL", {PyGenConstants::kCtypesBool, "List[bool]", "list of booleans"}}};

    auto it = type_map.find(av_type);
    if (it == type_map.end()) {
      throw std::runtime_error("Unsupported Python type: " + av_type);
    }
    return it->second;
  }

  static std::string GetCtypesType(const TypeInfo &type_info) {
    return GetTypeMapping(type_info.av_type).ctypes_type;
  }

  static std::string GetTypeAnnotation(const TypeInfo &type_info) {
    return GetTypeMapping(type_info.av_type).type_annotation;
  }

  static std::string GetTypeDescription(const TypeInfo &type_info) {
    return GetTypeMapping(type_info.av_type).type_description;
  }
};

// ==================== 名称生成工具 ====================

class NameGenerator {
 public:
  static std::string PyOutputStructName(const OpDescPtr &op) {
    return op->GetType() + PyGenConstants::kOutputSuffix;
  }

  static std::string CtypesStructName(const OpDescPtr &op) {
    return PyGenConstants::kCtypesPrefix + PyOutputStructName(op);
  }

  static std::string MakePerOpFileName(const std::string &op_type) {
    return PyGenConstants::kPerOpFilePrefix + op_type;
  }
};

// ==================== 输出类型处理工具 ====================

class OutputTypeHandler {
 public:
  static bool IsSingleOutput(OutputType output_type) {
    return output_type == OutputType::kNoOutput || output_type == OutputType::kOneOutput;
  }

  static bool IsMultiOutput(OutputType output_type) {
    return output_type == OutputType::kMultiOutput;
  }

  static std::string GetCtypesReturnType(const OpDescPtr &op) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        return PyGenConstants::kTensorHolderPtrType + std::string("  # EsCTensorHolder指针");
      case OutputType::kMultiOutput:
        return NameGenerator::CtypesStructName(op) + "  # " + CGenerator::OutputStructName(op);
    }
    return "";
  }

  static std::string GetReturnTypeAnnotation(const OpDescPtr &op) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        return " -> " + std::string(PyGenConstants::kTensorHolderType);
      case OutputType::kMultiOutput:
        return " -> " + NameGenerator::PyOutputStructName(op);
    }
    return "";
  }

  static std::string GetReturnDescription(const OpDescPtr &op) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
        return "        New TensorHolder object(does not produce an output, so the returned cannot be used to "
               "connect edges)";
      case OutputType::kOneOutput:
        return "        New TensorHolder object";
      case OutputType::kMultiOutput:
        return "        " + NameGenerator::PyOutputStructName(op) + " object containing multiple outputs";
    }
    return "";
  }
};

// ==================== 字符串处理工具 ====================

class StringConverter {
 public:
  static std::string ConvertCppDefaultToPython(const std::string &default_val, const std::string &av_type) {
    if (av_type == "VT_STRING") {
      return ConvertStringToPython(default_val);
    } else if (av_type == "VT_BOOL") {
      return (default_val == PyGenConstants::kTrueValue) ? PyGenConstants::kPythonTrue : PyGenConstants::kPythonFalse;
    } else if (av_type == "VT_DATA_TYPE") {
      return PyGenConstants::kDataTypePrefix + default_val.substr(PyGenConstants::kGePrefixLength);
    } else if (av_type == "VT_LIST_INT" || av_type == "VT_LIST_FLOAT") {
      return ConvertCppListToPython(default_val);
    } else if (av_type == "VT_LIST_BOOL") {
      return ConvertCppBoolListToPython(default_val);
    }
    return default_val;
  }

 private:
  static std::string ConvertStringToPython(const std::string &default_val) {
    // 如果已经有双引号且引号内字符合法
    if (default_val.length() >= 2U && default_val.front() == '"' && default_val.back() == '"') {
      return default_val;
    }
    // 否则添加双引号
    return "\"" + default_val + "\"";
  }

  static std::string ConvertCppListToPython(const std::string &default_val) {
    if (default_val.empty() || default_val == "{}") {
      return PyGenConstants::kEmptyList;
    }
    if (default_val.front() == '{' && default_val.back() == '}') {
      return "[" + default_val.substr(1U, default_val.length() - 2U) + "]";
    }
    return default_val;
  }

  static std::string ConvertCppBoolListToPython(const std::string &default_val) {
    if (default_val.empty() || default_val == "{}") {
      return PyGenConstants::kEmptyList;
    }
    if (default_val.front() == '{' && default_val.back() == '}') {
      std::string content = default_val.substr(1U, default_val.length() - 2U);
      return "[" + ConvertBoolValuesInString(content) + "]";
    }
    return default_val;
  }

  static std::string ConvertBoolValuesInString(const std::string &content) {
    std::string result;
    size_t pos = 0;
    while (pos < content.length()) {
      // 跳过空格和逗号
      while (pos < content.length() && (content[pos] == ' ' || content[pos] == ',')) {
        if (content[pos] == ',') {
          result += ", ";
        }
        pos++;
      }
      if (pos >= content.length()) break;

      // 检查是否是true或false
      if (content.substr(pos, PyGenConstants::kTrueLength) == PyGenConstants::kTrueValue) {
        result += PyGenConstants::kPythonTrue;
        pos += PyGenConstants::kTrueLength;
      } else if (content.substr(pos, PyGenConstants::kFalseLength) == PyGenConstants::kFalseValue) {
        result += PyGenConstants::kPythonFalse;
        pos += PyGenConstants::kFalseLength;
      } else {
        // 其他字符直接添加
        result += content[pos];
        pos++;
      }
    }
    return result;
  }
};

}  // namespace es
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_UTILS_H_
