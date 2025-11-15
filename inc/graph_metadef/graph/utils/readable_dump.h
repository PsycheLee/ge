/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_GRAPH_UTILS_READABLE_DUMP_H_
#define INC_GRAPH_UTILS_READABLE_DUMP_H_

#include <sstream>
#include <string>
#include <vector>
#include <google/protobuf/text_format.h>

#include "graph/debug/ge_util.h"
#include "common/checker.h"
#include "graph/node.h"
#include "graph/serialization/attr_serializer_registry.h"

namespace ge {
static constexpr const char *const kIndentZero = "";   // 0个空格
static constexpr const char *const kIndentTwo = "  ";  // 2个空格
static constexpr const char *const kNetOutput = "NetOutput";
static constexpr int32_t kAttrTensorShowNum = 6;
static constexpr int32_t kAttrTensorShowNumHalf = static_cast<int32_t>(kAttrTensorShowNum / 2);
// FP16 常量定义
static constexpr uint16_t kFp16ManMask = 0x03FFU;
static constexpr int16_t kFp16ExpBias = 15;
static constexpr int16_t kFp32ExpBias = 127;
static constexpr uint16_t kFp16ManHideBit = 0x0400U;

// Union for type punning to avoid strict aliasing violation
union Fp32Bits {
  uint32_t u;
  float f;
};

/**
 * @brief 将 FP16 (uint16_t) 转换为 float
 * @param fp16_val FP16 的位模式 (uint16_t)
 * @return 转换后的 float 值
 * @note 参考 compiler/graphcompiler/engines/nneng/utils/common/math_util.cc 的实现
 * 当前不能反向依赖，所以自己实现了一份
 */
inline float Fp16ToFloat(uint16_t fp16_val) {
  // 提取符号位、指数位、尾数位
  uint16_t sign = (fp16_val >> 15) & 0x1U;
  int16_t exp = (fp16_val >> 10) & 0x1FU;
  uint16_t man = ((fp16_val >> 0) & 0x3FFU) | ((((fp16_val >> 10) & 0x1FU) > 0 ? 1U : 0U) * 0x400U);

  // 处理无穷大和 NaN（exp == 0x1F）
  if (exp == 0x1F) {
    Fp32Bits result_bits{};
    result_bits.u =
        (static_cast<uint32_t>(sign) << 31) | (0xFFU << 23) | ((static_cast<uint32_t>(man) & kFp16ManMask) << 13);
    return result_bits.f;
  }

  // 对于非规格化数，将指数设为1（为规范化做准备）
  if (exp == 0) {
    exp = 1;
  }

  while (man != 0 && (man & kFp16ManHideBit) == 0) {
    man <<= 1;
    exp--;
  }

  auto fp32_sign = static_cast<uint32_t>(sign);
  uint32_t fp32_exp;
  uint32_t fp32_man;

  if (man == 0) {
    fp32_exp = 0;
    fp32_man = 0;
  } else {
    // 转换为 FP32 格式
    fp32_exp = static_cast<uint32_t>(exp - kFp16ExpBias + kFp32ExpBias);
    fp32_man = (static_cast<uint32_t>(man) & kFp16ManMask) << 13;
  }

  Fp32Bits fp32_bits{};
  fp32_bits.u = (fp32_sign << 31) | (fp32_exp << 23) | (fp32_man & 0x7FFFFFU);
  return fp32_bits.f;
}
class ReadableDump {
 private:
  class OutputHandler;

 public:
  ReadableDump() = delete;
  ReadableDump(const ReadableDump&) = delete;
  ReadableDump& operator=(const ReadableDump&) = delete;
  ~ReadableDump() = delete;

  /**
   * @brief 生成Readable Dump主函数
   * @param readable_ss 字符串流
   * @param graph Dump图
   */
  static Status GenReadableDump(std::stringstream &readable_ss, const ComputeGraphPtr &graph);

 private:
  class OutputHandler {
   public:
    OutputHandler() = default;
    ~OutputHandler() = default;

    std::unordered_map<std::string, std::shared_ptr<std::vector<std::string>>> &GetNodeToOutputsMap() {
      return node_to_outputs_;
    }
    std::string GetOutputRet() {
      std::stringstream index;
      if (index_ == 0) {
        index << "ret";
        index_++;
      } else {
        index << "ret_" << index_++;
      }
      return index.str();
    }
    void GenNodeToOutputsMap(const ge::ComputeGraphPtr &graph) {
      for (const auto &node : graph->GetDirectNode()) {
        if (node->GetOpDesc()->GetType() != kNetOutput) {
          std::shared_ptr<std::vector<std::string>> output_rets = ComGraphMakeShared<std::vector<std::string>>();
          if (output_rets == nullptr) {
            REPORT_INNER_ERR_MSG("E18888", "Initial output vector failed");
            GELOGE(GRAPH_FAILED, "[OutputHandler][GenNodeToOutputsMap] failed to initial output vector");
            return;
          }
          if (node->GetAllOutDataAnchorsPtr().size() <= 1) {
            output_rets->emplace_back(node->GetName());
          } else {
            for (const auto output_idx : node->GetAllOutDataAnchorsPtr()) {
              if (output_idx != nullptr) {
                output_rets->emplace_back(GetOutputRet());
              }
            }
          }

          node_to_outputs_.emplace(node->GetName(), output_rets);
        }
      }
    }

   private:
    int32_t index_ = 0;
    std::unordered_map<std::string, std::shared_ptr<std::vector<std::string>>> node_to_outputs_{};
  };

  /**
   * @brief 生成节点Readable Dump
   * @param readable_ss 字符串流
   * @param node Dump节点
   * @param output_handler 节点输出处理器
   */
  static void GenNodeDump(std::stringstream &readable_ss, OutputHandler &output_handler, const Node *node);

  /**
   * @brief 获取实例名称
   * @param name 实例名
   * @param indent 前空行
   * @return Readable Dump节点名或输出名
   */
  static std::string GetInstanceName(const std::string &name, const std::string &indent = kIndentTwo);

  /**
   * @brief 获取节点出度
   * @param node 节点
   * @return 节点出度字符串
   */
  static std::string GetNodeOutDegree(const Node *node);

  /**
   * @brief 获取节点IR类型
   * @param node 节点
   * @return 节点IR类型字符串
   */
  static std::string GetNodeType(const Node *node);

  /**
   * @brief 获取节点入参实例
   * @param node 节点
   * @param output_handler 节点输出处理器
   * @return 节点实例入参字符串
   */
  static std::string GetNodeInputInstance(const Node *node, OutputHandler &output_handler);

  /**
   * @brief 生成节点的可读入参信息
   * @param readable_ss 字符串流
   * @param node 节点
   * @param output_handler 节点输出处理器
   */
  static void GenNodeInputs(std::stringstream &readable_ss, const Node *node, OutputHandler &output_handler);

  static std::string GetAttrValueStr(const OpDescPtr &op_desc, const std::string &attr_name, const AnyValue &attr_value,
                                     const std::string &av_type);

  /**
   * @brief 生成节点属性信息
   * @param readable_ss 字符串流
   * @param node 节点
   */
  static void GenNodeAttrs(std::stringstream &readable_ss, const Node *node);

  /**
   * @brief 获取节点输出实例的出度信息
   * @param node 节点
   * @param index 节点输出下标
   * @return 节点输出实例的出度字符串
   */
  static std::string GetOutputOutDegree(const Node *node, int32_t index);

  /**
   * @brief 当节点包含多数出时，生成多数出信息，输出实例名称按照'ret', 'ret_1', 'ret_2'递增
   * @param readable_ss 字符串流
   * @param node Dump节点
   * @param output_handler 输出处理器
   */
  static void GenMultipleOutputsIfNeeded(std::stringstream &readable_ss, const Node *node,
                                         OutputHandler &output_handler);

  /**
   * @brief 获取图的输出实例信息
   * @param graph_output_ss 字符串流
   * @param net_output 图的NetOutput节点
   * @param output_handler 节点输出处理器
   */
  static void GenGraphOutput(std::stringstream &graph_output_ss, const Node *net_output, OutputHandler &output_handler);

  static std::string ConvertTensorValue(const Tensor &tensor, DataType value_type, const std::string &sep);
};
}  // namespace ge

#endif  // INC_GRAPH_UTILS_READABLE_DUMP_H_
