/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "load_to_nddma_template.h"
#include "graph_utils.h"

namespace optimize {

std::string LoadToNddmaTemplate::GenName(const std::string &general_case_name) {
  return general_case_name + "_load_to_nddma";
}

/**
 * 功能：将尾轴transpose的load节点替换为nddma节点；
 * 与naddma_template的区别：这里仅处理load，而nddma模板则处理load + brc或load + cast
 */
Status LoadToNddmaTemplate::GenNddmaNode(const ge::AscNodePtr &node_load) {
  GE_CHECK_NOTNULL(node_load);
  GE_CHECK_NOTNULL(node_load->GetOpDesc());

  node_load->GetOpDesc()->SetType("Nddma");
  node_load->attr.type = "Nddma";
  return ge::SUCCESS;
}

/**
 * 功能：判断尾轴是否做了transpose
 * 判断逻辑：tensor的最后一根有效轴和向量化的最后一根有效轴是否不同
 */
bool LoadToNddmaTemplate::IsTailAxisTranspose(const ge::AscNodePtr &node_load) {
  auto attr = node_load->outputs[0].attr;
  GE_ASSERT_TRUE(attr.vectorized_axis.size() > 0, "Node %s with unexpeced vectorized axis.", node_load->GetNamePtr());

  auto last_valid_axis_index = attr.axis.size();
  for (auto id = attr.vectorized_axis.rbegin(); id != attr.vectorized_axis.rend(); ++id) {
    size_t reverse_pos = std::distance(attr.vectorized_axis.rbegin(), id);
    const size_t index = attr.vectorized_axis.size() - reverse_pos - 1;
    if (ge::SymbolicUtils::StaticCheckEq(attr.vectorized_strides[index], ge::sym::kSymbolZero) == ge::kTrue) {
      continue;
    }
    auto iter = std::find(attr.axis.begin(), attr.axis.end(), *id);
    GE_ASSERT_TRUE(iter != attr.axis.end(), "Can not find vectorized axis [%ld], axis attr may be invalid.", *id);
    last_valid_axis_index = std::distance(attr.axis.begin(), iter);
    break;
  }

  if (last_valid_axis_index >= attr.axis.size()) {
    GELOGD("Node %s with unexpeced vectorized strides.", node_load->GetNamePtr());
    return false;
  }

  for (auto id = attr.axis.begin() + last_valid_axis_index + 1; id != attr.axis.end(); ++id) {
    size_t index = std::distance(attr.axis.begin(), id);
    if (ge::SymbolicUtils::StaticCheckNe(attr.strides[index], ge::sym::kSymbolZero) == ge::kTrue) {
      return true;
    }
  }
  return false;
}

/**
 * 生成NDDMA模版，具体逻辑如下：
 * 1. 遍历图上所有节点，找到load节点时，判断是否为输出多引用，若不是则继续执行步骤2
 * 2. 判断load节点的尾轴是否做了transpose，若是则将load替换为nddma节点
 */
ge::Status LoadToNddmaTemplate::Generate(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                   ge::AscGraph &new_case) {
  bool is_nddma_generated = false;
  for (const auto &node : new_case.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (!ge::ops::IsOps<ge::ascir_op::Load>(node)) {
      continue;
    }
    if (IsTailAxisTranspose(node)) {
      GE_ASSERT_SUCCESS(GenNddmaNode(node));
      is_nddma_generated = true;
    }
  }
  if (!is_nddma_generated) {
    GELOGD("No load_to_nddma template generated.");
    return ge::FAILED;
  }
  GE_ASSERT_SUCCESS(ScheduleUtils::TopologicalSorting(new_case));
  return ge::SUCCESS;
}

bool LoadToNddmaTemplate::NeedDropBasedCase(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                      const ge::AscGraph &new_case) {
  return true;
}

}  // namespace optimize