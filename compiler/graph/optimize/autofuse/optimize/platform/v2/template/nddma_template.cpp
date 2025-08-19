/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "nddma_template.h"

namespace optimize {

std::string NddmaTemplate::GenName(const std::string &general_case_name) {
  return general_case_name + "_nddma";
}

/**
 * 生成NDDMA节点，具体逻辑如下：
 * 1. 创建nddma节点
 * 2. 设置nddma节点的InputDesc/attr/type/name/id
 * 3. 将load的输入作为nddma的输入并删除load节点
 * 4. 将nddma的输出作为brc的输出并删除brc节点
 * 5. 将nddma输入/输出的attr分别设为load的输入attr和brc的输出attr，特别注意此处nddma输出attr的strides需要设为load输出attr的strides
 */
Status NddmaTemplate::GenNddmaNode(const ge::AscNodePtr &node_load, const ge::AscNodePtr &node_brc,
                                   ge::AscGraph &new_case) {
  GE_CHECK_NOTNULL(node_load);
  GE_CHECK_NOTNULL(node_load->GetOpDesc());
  GE_CHECK_NOTNULL(node_brc);
  const std::string node_name = "nddma" + std::to_string(node_load->GetOpDesc()->GetId());
  ge::ascir_op::Nddma nddma_op(node_name.c_str());
  auto nddma_node = new_case.AddNode(nddma_op);
  GE_CHECK_NOTNULL(nddma_node);
  GE_CHECK_NOTNULL(nddma_node->GetOpDesc());
  nddma_node->GetOpDesc()->AddInputDesc(0U, node_load->GetOpDesc()->GetInputDesc(0U));
  const auto &nddma_in_anchor = nddma_node->GetInDataAnchor(0);
  const auto &nddma_out_anchor = nddma_node->GetOutDataAnchor(0);
  const auto load_input_attr = node_load->inputs[0].attr;
  const auto load_output_attr = node_load->outputs[0].attr;
  const auto brc_output_attr = node_brc->outputs[0].attr;
  nddma_node->attr.sched = node_load->attr.sched;
  nddma_node->attr.api = node_load->attr.api;
  GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNodeDst(new_case, std::dynamic_pointer_cast<ge::AscNode>(node_load),
                                                 nddma_in_anchor));
  GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNode(new_case, std::dynamic_pointer_cast<ge::AscNode>(node_brc),
                                              nddma_out_anchor));
  GE_CHECK_GE(nddma_node->GetAllInDataAnchorsSize(), 1U);
  nddma_node->inputs[0].attr = load_input_attr;
  nddma_node->outputs[0].attr = brc_output_attr;
  nddma_node->outputs[0].attr.strides = load_output_attr.strides;
  return ge::SUCCESS;
}

/**
 * 生成NDDMA模版，具体逻辑如下：
 * 1. 遍历图上所有节点，找到load节点时，判断是否为输出多引用，若不是则继续执行步骤2
 * 2. 判断load节点的输出是否为brc节点，若是则将load和brc合并为nddma节点
 */
ge::Status NddmaTemplate::Generate(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                   ge::AscGraph &new_case) {
  bool is_nddma_generated = false;
  for (const auto &node : new_case.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (!ge::ops::IsOps<ge::ascir_op::Load>(node)) {
      continue;
    }
    if (node->GetOutAllNodes().size() > 1UL) {
      GELOGD("Node %s with single output and multiple refs, do not support nddma.", node->GetNamePtr());
      continue;
    }
    for (auto &out_node : node->GetOutAllNodes()) {
      GE_CHECK_NOTNULL(out_node);
      GE_CHECK_NOTNULL(out_node->GetOpDesc());
      if (ge::ops::IsOps<ge::ascir_op::Broadcast>(out_node)) {
        GE_ASSERT_SUCCESS(GenNddmaNode(node, std::dynamic_pointer_cast<ge::AscNode>(out_node), new_case));
        is_nddma_generated = true;
      }
    }
  }
  if (!is_nddma_generated) {
    GELOGD("No nddma template generated.");
    return ge::FAILED;
  }
  GE_ASSERT_SUCCESS(ScheduleUtils::TopologicalSorting(new_case));
  return ge::SUCCESS;
}

bool NddmaTemplate::NeedDropBasedCase(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                      const ge::AscGraph &new_case) {
  return false;
}

}  // namespace optimize