/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_
#define INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_

#include <cstdint>
#include <memory>
#include "graph/attr_value.h"
#include "graph/gnode.h"

namespace ge {

/**
 * @brief 基于 IR 恢复的节点构建器
 *
 * 用户只需提供节点类型、名称、输入/输出端口名称和属性，
 * 构建器从算子注册表中恢复完整的 IR 定义（ir_inputs, ir_outputs,
 * ir_attr_names 等），保证返回的 GNode IR 信息完整且合法。
 *
 * 执行流程：
   *   1. 参数校验
   *   2. 创建节点（有输入输出描述，无 IR 定义）
   *   3. 写入属性
   *   4. 恢复 IR 定义
   *   5. 添加到 Graph
   *   6. 恢复成功返回 unique_ptr<GNode>；恢复失败返回 nullptr
 *
 * 约束：
 *   - 节点类型必须在 OperatorFactory 中有注册，否则 Build 返回 nullptr
 *   - 输入/输出名称需与算子 IR 定义中的名称一致
 *   - Builder 对象调用 Build 后不应再次使用
 *   - 本 Builder 仅依赖 RecoverOpDescIrDefinition 恢复 IR 元信息并做 IR 兼容性检查，
 *     不覆盖必选输入是否齐全、动态输入实例是否完整、属性是否完备等实例级完整校验；
 *     如需完备校验，建议使用 ES 构图接口
 */
class GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY IrRecoverableNodeBuilder {
 public:
  explicit IrRecoverableNodeBuilder(Graph &graph);
  ~IrRecoverableNodeBuilder();

  IrRecoverableNodeBuilder(const IrRecoverableNodeBuilder &) = delete;
  IrRecoverableNodeBuilder &operator=(const IrRecoverableNodeBuilder &) = delete;

  /**
   * @brief 设置节点类型（必填）
   * @param type 算子类型，如 "Add"、"MatMul" 等，需在 OperatorFactory 中注册
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Type(const char_t *type);

  /**
   * @brief 设置节点名称（选填）
   * @param name 节点名称
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Name(const char_t *name);

  /**
   * @brief 添加输入端口
   * @param name 输入名称，需与算子 IR 定义中的输入名称一致
   * 默认 TensorDesc 为 DT_FLOAT + FORMAT_ND，若需指定数据类型或格式请使用带 desc 参数的重载
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddInput(const char_t *name);

  /**
   * @brief 添加带描述的输入端口
   * @param name 输入名称
   * @param desc 输入张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddInput(const char_t *name, const TensorDesc &desc);

  /**
   * @brief 添加动态输入端口，展开为 name0, name1, ..., nameN-1
   * @param name 动态输入基名称
   * @param num 实例数量
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddDynamicInput(const char_t *name, uint32_t num);

  /**
   * @brief 添加带描述的动态输入端口
   * @param name 动态输入基名称
   * @param num 实例数量
   * @param desc 输入张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddDynamicInput(const char_t *name, uint32_t num, const TensorDesc &desc);

  /**
   * @brief 添加输出端口
   * @param name 输出名称，需与算子 IR 定义中的输出名称一致
   * 默认 TensorDesc 为 DT_FLOAT + FORMAT_ND，若需指定数据类型或格式请使用带 desc 参数的重载
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddOutput(const char_t *name);

  /**
   * @brief 添加带描述的输出端口
   * @param name 输出名称
   * @param desc 输出张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddOutput(const char_t *name, const TensorDesc &desc);

  /**
   * @brief 添加动态输出端口，展开为 name0, name1, ..., nameN-1
   * @param name 动态输出基名称
   * @param num 实例数量
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddDynamicOutput(const char_t *name, uint32_t num);

  /**
   * @brief 添加带描述的动态输出端口
   * @param name 动态输出基名称
   * @param num 实例数量
   * @param desc 输出张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddDynamicOutput(const char_t *name, uint32_t num, const TensorDesc &desc);

  /**
   * @brief 设置节点属性
   * @param name 属性名称
   * @param value 属性值，通过 AttrValue::SetAttrValue 构造
   *
   * 示例：
   *   AttrValue axis;
   *   axis.SetAttrValue(static_cast<int64_t>(1));
   *   builder.Attr("axis", axis);
   *
   * Build 时先写入用户属性，再由 IR 恢复补全默认属性（不覆盖已有值）。
   *
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Attr(const char_t *name, const AttrValue &value);

  /**
   * @brief 构建节点，执行 IR 恢复，添加到 Graph
   *
   * @param[out] error_message 构建失败时的错误信息
   * @return 成功返回 unique_ptr<GNode>（已被添加到 Graph，error_message 被清空）；失败返回 nullptr
   */
  std::unique_ptr<GNode> Build(AscendString &error_message);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ge

#endif  // INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_
