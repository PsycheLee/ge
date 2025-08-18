/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "compliant_node_builder.h"
#include "graph/graph.h"
#include "common/checker.h"
namespace ge {
CompliantNodeBuilder &CompliantNodeBuilder::OpType(const char_t *type) {
  type_ = type;
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::IrDefInputs(std::vector<IrInputDef> input_ir_def) {
  ir_def_inputs_ = std::move(input_ir_def);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::IrDefOutputs(std::vector<IrOutputDef> output_ir_def) {
  ir_def_outputs_ = std::move(output_ir_def);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::IrDefAttrs(std::vector<IrAttrDef> attr_ir_def) {
  ir_def_attrs_ = std::move(attr_ir_def);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::IrDefSubgraphs(std::vector<IrSubgraphDef> subgraph_ir_def) {
  ir_def_subgraphs_ = std::move(subgraph_ir_def);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::Name(const char_t *name) {
  name_ = name;
  return *this;
}
GNode CompliantNodeBuilder::Build() const {
  GE_ASSERT_NOTNULL(owner_graph_);
  AnyTypeOperator op{name_.c_str(), type_.c_str()};
  RegisterInputs(op);
  RegisterOutputs(op);
  GE_ASSERT_SUCCESS(UpdateOutputDescs(op));
  GE_ASSERT_SUCCESS(RegisterAttrs(op));
  GE_ASSERT_SUCCESS(RegisterSubgraphs(op));

  op.BreakConnect();
  return owner_graph_->AddNodeByOp(op);
}

void CompliantNodeBuilder::RegisterInputs(AnyTypeOperator &op) const {
  for (const auto &input : ir_def_inputs_) {
    if (input.ir_input_type == kEsIrInputRequired) {
      op.InputRegister(input.name.c_str(), input.symbol_id.c_str());
    } else if (input.ir_input_type == kEsIrInputOptional) {
      op.OptionalInputRegister(input.name.c_str(), input.symbol_id.c_str());
    } else {
      op.DynamicInputRegister(input.name.c_str(), 0, input.symbol_id.c_str(), true);
      auto iter = dynamic_input_ir_names_to_inst_num_.find(input.name);
      if (iter != dynamic_input_ir_names_to_inst_num_.end()) {
        op.DynamicInputRegister(input.name.c_str(), iter->second, true);
      }
    }
  }
}

void CompliantNodeBuilder::RegisterOutputs(AnyTypeOperator &op) const {
  for (const auto &output : ir_def_outputs_) {
    if (output.ir_output_type == kEsIrOutputRequired) {
      op.OutputRegister(output.name.c_str(), output.symbol_id.c_str());
    } else {
      op.DynamicOutputRegister(output.name.c_str(), 0, output.symbol_id.c_str(), true);
      auto iter = dynamic_output_ir_names_to_inst_num_.find(output.name);
      if (iter != dynamic_output_ir_names_to_inst_num_.end()) {
        op.DynamicOutputRegister(output.name.c_str(), iter->second, true);
      }
    }
  }
}

Status CompliantNodeBuilder::UpdateOutputDescs(AnyTypeOperator &op) const {
  for (const auto &output_name_and_td : output_names_to_td_) {
    GE_ASSERT_GRAPH_SUCCESS(op.UpdateOutputDesc(output_name_and_td.first.c_str(), output_name_and_td.second));
  }
  return SUCCESS;
}

Status CompliantNodeBuilder::RegisterAttrs(AnyTypeOperator &op) const {
  for (const auto &attr : ir_def_attrs_) {
    if (attr.ir_attr_type == kEsAttrRequired) {
      op.RequiredAttrWithTypeRegister(attr.attr_name.c_str(), attr.attr_data_type.c_str());
      (void)op.SetAttr(attr.attr_name.c_str(), attr.attr_default_value);
    } else {
      op.AttrRegister(attr.attr_name.c_str(), attr.attr_default_value);
    }
  }
  return SUCCESS;
}

Status CompliantNodeBuilder::RegisterSubgraphs(AnyTypeOperator &op) const {
  uint32_t subgraph_instance_num = 0;
  for (const auto &subgraph_def : ir_def_subgraphs_) {
    if (subgraph_def.subgraph_type == kEsSubgraphStatic) {
      const std::string ir_subgraph_name = subgraph_def.name;
      op.SubgraphRegister(ir_subgraph_name.c_str(), false);
      op.SubgraphCountRegister(ir_subgraph_name.c_str(), 1U);
      auto iter = ir_names_to_subgraphs_.find(ir_subgraph_name);
      GE_ASSERT_TRUE(iter != ir_names_to_subgraphs_.end(), "ir name %s not exist", ir_subgraph_name.c_str());
      GE_ASSERT_TRUE(iter->second.size() == 1U, "ir name %s should have only one subgraph instance, but given is %zu",
                     ir_subgraph_name.c_str(), iter->second.size());
      GE_ASSERT_GRAPH_SUCCESS(op.SetSubgraphInstanceName(subgraph_instance_num++, iter->second.front().c_str()));
    } else {
      GE_ASSERT_TRUE(subgraph_def.subgraph_type == kEsSubgraphDynamic);
      const std::string ir_subgraph_name = subgraph_def.name;
      op.SubgraphRegister(ir_subgraph_name.c_str(), true);
      auto iter = ir_names_to_subgraphs_.find(ir_subgraph_name);
      GE_ASSERT_TRUE(iter != ir_names_to_subgraphs_.end(), "ir name %s not exist", ir_subgraph_name.c_str());
      GE_ASSERT_TRUE(!iter->second.empty());
      op.SubgraphCountRegister(ir_subgraph_name.c_str(), iter->second.size());
      for (const auto &subgraph_ins_name : iter->second) {
        GE_ASSERT_GRAPH_SUCCESS(op.SetSubgraphInstanceName(subgraph_instance_num++, subgraph_ins_name.c_str()));
      }
    }
  }
  return SUCCESS;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceDynamicInputNum(const char_t *ir_name, int32_t num) {
  dynamic_input_ir_names_to_inst_num_[ir_name] = num;
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceDynamicOutputNum(const char_t *ir_name, int32_t num) {
  dynamic_output_ir_names_to_inst_num_[ir_name] = num;
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputShape(const char_t *name, const vector<int64_t> &shape) {
  return InstanceOutputOriginShape(name, shape).InstanceOutputStorageShape(name, shape);
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputOriginShape(const char_t *name,
                                                                      const vector<int64_t> &shape) {
  auto &td = output_names_to_td_[name];
  td.SetOriginShape(Shape{shape});
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputStorageShape(const char_t *name,
                                                                       const vector<int64_t> &shape) {
  auto &td = output_names_to_td_[name];
  td.SetShape(Shape{shape});
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputDataType(const char_t *name, const ge::DataType data_type) {
  auto &td = output_names_to_td_[name];
  td.SetDataType(data_type);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceSubgraphs(const char_t *name,
                                                              const vector<std::string> &sub_graphs) {
  ir_names_to_subgraphs_[name] = sub_graphs;
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputFormat(const char_t *name, ge::Format format) {
  return InstanceOutputOriginFormat(name, format).InstanceOutputStorageFormat(name, format);
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputOriginFormat(const char_t *name, ge::Format format) {
  auto &td = output_names_to_td_[name];
  td.SetOriginFormat(format);
  return *this;
}
CompliantNodeBuilder &CompliantNodeBuilder::InstanceOutputStorageFormat(const char_t *name, ge::Format format) {
  auto &td = output_names_to_td_[name];
  td.SetFormat(format);
  return *this;
}
}  // namespace ge