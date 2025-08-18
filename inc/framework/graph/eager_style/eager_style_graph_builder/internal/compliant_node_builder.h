/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
#include <vector>
#include <string>
#include <utility>
#include "graph/attr_value.h"
#include "graph/gnode.h"
#include "graph/operator.h"
#include "ge_common/ge_api_types.h"

namespace ge {
template <typename T>
AttrValue CreateFrom(T &&t) {
  AttrValue av;
  av.SetAttrValue(std::forward<T>(t));
  return av;
}
class CompliantNodeBuilder {
 public:
  class AnyTypeOperator : public Operator {
   public:
    AnyTypeOperator(const char_t *name, const char_t *type) : Operator(name, type) {}
    using Operator::DynamicInputRegister;
    using Operator::InputRegister;
    using Operator::OptionalInputRegister;

    using Operator::DynamicOutputRegister;
    using Operator::OutputRegister;

    using Operator::AttrRegister;
    using Operator::RequiredAttrWithTypeRegister;

    using Operator::SubgraphRegister;
  };
  //
  enum IrAttrType { kEsAttrRequired, kEsAttrOptional };

  enum SubgraphType { kEsSubgraphStatic, kEsSubgraphDynamic, kEsSubgraphEnd };

  enum IrInputType { kEsIrInputRequired, kEsIrInputOptional, kEsIrInputDynamic, kEsIrInputTypeEnd };

  enum IrOutputType { kEsIrOutputRequired, kEsIrOutputDynamic, kEsIrOutputTypeEnd };
  struct IrAttrDef {
    std::string attr_name;
    IrAttrType ir_attr_type;
    std::string attr_data_type;  // see `kIrAttrTypesMap` in `operator.cc`
    AttrValue attr_default_value;
  };
  struct IrInputDef {
    std::string name;
    IrInputType ir_input_type;
    std::string symbol_id;
  };
  struct IrOutputDef {
    std::string name;
    IrOutputType ir_output_type;
    std::string symbol_id;
  };
  struct IrSubgraphDef {
    std::string name;
    SubgraphType subgraph_type;
  };

 public:
  explicit CompliantNodeBuilder(ge::Graph *graph) : owner_graph_(graph) {}
  CompliantNodeBuilder &OpType(const char_t *type);

  CompliantNodeBuilder &IrDefInputs(std::vector<IrInputDef> input_ir_def);
  CompliantNodeBuilder &IrDefOutputs(std::vector<IrOutputDef> output_ir_def);
  CompliantNodeBuilder &IrDefAttrs(std::vector<IrAttrDef> attr_ir_def);
  CompliantNodeBuilder &IrDefSubgraphs(std::vector<IrSubgraphDef> subgraph_ir_def);

  CompliantNodeBuilder &Name(const char_t *name);
  CompliantNodeBuilder &InstanceDynamicInputNum(const char_t *ir_name, int32_t num);
  CompliantNodeBuilder &InstanceDynamicOutputNum(const char_t *ir_name, int32_t num);
  CompliantNodeBuilder &InstanceOutputDataType(const char_t *name, ge::DataType data_type);
  CompliantNodeBuilder &InstanceOutputShape(const char_t *name, const std::vector<int64_t> &shape);
  CompliantNodeBuilder &InstanceOutputOriginShape(const char_t *name, const std::vector<int64_t> &shape);
  CompliantNodeBuilder &InstanceOutputStorageShape(const char_t *name, const std::vector<int64_t> &shape);
  CompliantNodeBuilder &InstanceOutputFormat(const char_t *name, ge::Format format);
  CompliantNodeBuilder &InstanceOutputOriginFormat(const char_t *name, ge::Format format);
  CompliantNodeBuilder &InstanceOutputStorageFormat(const char_t *name, ge::Format format);
  CompliantNodeBuilder &InstanceSubgraphs(const char_t *name, const std::vector<std::string> &sub_graphs);

  ge::GNode Build() const;

 private:
  void RegisterInputs(AnyTypeOperator &op) const;
  void RegisterOutputs(AnyTypeOperator &op) const;
  Status UpdateOutputDescs(AnyTypeOperator &op) const;
  Status RegisterAttrs(AnyTypeOperator &op) const;
  Status RegisterSubgraphs(AnyTypeOperator &op) const;

 private:
  ge::Graph *owner_graph_{nullptr};
  // ir definitions
  std::string type_;
  std::vector<IrInputDef> ir_def_inputs_;
  std::vector<IrOutputDef> ir_def_outputs_;
  std::vector<IrAttrDef> ir_def_attrs_;
  std::vector<IrSubgraphDef> ir_def_subgraphs_;

  // instance info
  std::string name_;
  std::unordered_map<std::string, int32_t> dynamic_input_ir_names_to_inst_num_;
  std::unordered_map<std::string, int32_t> dynamic_output_ir_names_to_inst_num_;
  std::unordered_map<std::string, TensorDesc> output_names_to_td_;
  std::unordered_map<std::string, std::vector<std::string>> ir_names_to_subgraphs_;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
