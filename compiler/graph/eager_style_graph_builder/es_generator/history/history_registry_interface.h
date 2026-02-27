/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_HISTORY_REGISTRY_INTERFACE_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_HISTORY_REGISTRY_INTERFACE_H_

#include <string>
#include <vector>

#include "history_registry_types.h"

namespace ge {
namespace es {
namespace history {
/**
 * 历史版本链
 * versions 与 proto_chain 一一对应，按 release_date 升序
 */
struct HistoryContext {
  std::vector<VersionMeta> versions;
  std::vector<IrOpProto> proto_chain;
};

/**
 * 加载历史原型链
 *
 * @param pkg_dir 历史原型库分包目录
 * @param window_versions 窗口内版本，按 release_date 升序
 * @param op_type 算子类型
 * @param warnings 记录跳过原因或校验失败原因
 * @return 通过校验的版本及对应 IrOpProto
 */
HistoryContext LoadHistoryChain(const std::string &pkg_dir,
                                const std::vector<VersionMeta> &window_versions,
                                const std::string &op_type,
                                std::vector<std::string> &warnings);

/**
 * 加载历史原型链
 *
 * @param pkg_dir 历史原型库分包目录
 * @param baseline_version 基线版本, 按照基线版本选取窗口内的历史原型，
 *                         若为空，则使用当前日期作为锚点选取窗口内的历史原型
 * @param op_type 算子类型
 * @param warnings 记录跳过原因或校验失败原因
 * @return 通过校验的版本及对应 IrOpProto
 */
HistoryContext LoadHistoryChain(const std::string &pkg_dir,
                                const std::string &baseline_version,
                                const std::string &op_type,
                                std::vector<std::string> &warnings);

enum class ParamCxxKind {
  kEsTensorLikeRef,
  kTensorHolderRef,
  kTensorHoldersVecRef,
  kDataType,
  kTensorUniquePtr,
  kListIntRef,
  kListFloatRef,
  kListBoolRef,
  kListTypeRef,
  kListListIntRef,
  kListStringRef,
  kGraphUniquePtr,
  kGraphsVec,
  kGraphBuilderRef,
  kGraphBuilderPtr,
  kInt64,
  kFloat,
  kBool,
  kCString,
  kNullptrT
};


enum class ParamRole {
  kUnknown,
  kInput,
  kDynamicOutputNum,
  kSubgraph,
  kOwnerBuilder,
  kAttr
};

struct Param {
  ParamCxxKind kind;
  std::string name;
  bool has_default = false;
  std::string default_expr;
  ParamRole role = ParamRole::kUnknown;
  std::string ir_name;
};

struct Signature {
  std::vector<Param> params;
  bool is_deleted = false;
  bool is_deprecated = false;
  std::string deprecate_msg;
};

enum class WarningCode {
  kFallbackToA0,
  kUpgradeToA1,
  kUpgradeToA2,
  kUnsupportedAttrType,
  kInvalidAttrDefaultValue
};

struct Warning {
  WarningCode code = WarningCode::kFallbackToA0;
  std::string detail;
};

struct OverloadPlan {
  std::vector<Signature> signatures;
  std::vector<Warning> warnings;
};

/**
 * 计划 C++ 算子重载
 * @param current 当前算子原型
 * @param history 历史算子原型链
 * @param warnings 记录计划失败原因
 * @return 重载计划
 */
OverloadPlan PlanCppOverloads(const IrOpProto &current,
                              const HistoryContext &history,
                              std::vector<std::string> &warnings);
} // namespace history
} // namespace es
} // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_HISTORY_REGISTRY_INTERFACE_H_
