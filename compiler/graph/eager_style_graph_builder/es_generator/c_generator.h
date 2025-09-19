/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_C_GENERATOR_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_C_GENERATOR_H_
#include <sstream>
#include <cstring>
#include "utils.h"
#include "graph/op_desc.h"
#include "generator_interface.h"

namespace {
inline constexpr const char *const kIndentFour = "    ";       // 4个空格
inline constexpr const char *const kIndentSix = "      ";      // 6个空格
inline constexpr const char *const kIndentEight = "        ";  // 8个空格
inline constexpr const char *const kIndentTen = "          ";  // 10个空格
}  // namespace

namespace ge {
namespace es {
class CGenerator : public ICodeGenerator {
 public:
  void GenOp(const OpDescPtr &op) override {
    auto ir_and_dts = GetAllIrAttrsNamesAndTypeInOrder(op);
    auto header_stream = GenOpHeaderStream(op, ir_and_dts);
    auto cc_stream = GenOpCCStream(op, ir_and_dts);
    op_type_to_hss_[op->GetType()] = std::move(header_stream);
    op_type_to_css_[op->GetType()] = std::move(cc_stream);
  }

  void ResetWhenGenFailed(const OpDescPtr &op) override {
    op_type_to_hss_.erase(op->GetType());
    op_type_to_css_.erase(op->GetType());
  }

  void GenAggregateHeader() override {
    GenAggregateHHead();
  }

  void GenAggregateIncludes(const std::vector<std::string> &sorted_op_types) override {
    for (const auto &op_type : sorted_op_types) {
      hss_ << "#include \"" << PerOpHeaderFileName(op_type) << "\"\n";
    }
    GenAggregateHTail();
  }

  std::string GetAggregateFileName() const override {
    return "es_" + module_name_ + "_ops_c.h";
  }

  std::stringstream &GetAggregateContentStream() override {
    return hss_;
  }

  std::string GetPerOpFileName(const std::string &op_type) const override {
    return PerOpHeaderFileName(op_type);
  }

  const std::unordered_map<std::string, std::stringstream> &GetPerOpContents() const override {
    return op_type_to_hss_;
  }

  void GenPerOpFiles(const std::string &output_dir, const std::vector<std::string> &op_types) override {
    // 生成 .h 文件
    WritePerOpFiles(output_dir, op_types, GetPerOpContents(),
                    [this](const std::string &op_type) { return GetPerOpFileName(op_type); });

    // 生成 .cpp 文件
    WritePerOpFiles(output_dir, op_types, GetPerOpCCSources(),
                    [](const std::string &op_type) { return PerOpSourceFileName(op_type); });
  }

  std::string GetGeneratorName() const override {
    return "C generator";
  }

  std::string GetCommentStart() const override {
    return "/**";
  }

  std::string GetCommentEnd() const override {
    return " */";
  }

  std::string GetCommentLinePrefix() const override {
    return " * ";
  }

  const std::unordered_map<std::string, std::stringstream> &GetPerOpCCSources() const {
    return op_type_to_css_;
  }
  static std::string PerOpHeaderFileName(const std::string &op_type) {
    return std::string("es_") + op_type + "_c.h";
  }
  static std::string PerOpSourceFileName(const std::string &op_type) {
    return std::string("es_") + op_type + ".cpp";
  }

  // 设置模块名，用于生成保护宏和文件名
  void SetModuleName(const std::string &module_name) {
    module_name_ = module_name;
  }

  // 设置保护宏前缀
  void SetHGuardPrefix(const std::string &h_guard_prefix) {
    h_guard_prefix_ = h_guard_prefix;
  }

  void GenAggregateHHead() {
    GenCopyright(hss_);
    hss_ << "\n#ifndef " << MakeGuardFromModule() << "\n";
    hss_ << "#define " << MakeGuardFromModule() << "\n";
    hss_ << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n";
  }
  void GenAggregateHTail() {
    hss_ << R"(
#ifdef __cplusplus
}
#endif
#endif
)";
  }
  static std::string FuncName(const std::string &op_type) {
    return "Es" + op_type;
  }

  static std::string OutputStructName(const OpDescPtr &op) {
    return FuncName(op->GetType()) + "Output";
  }

 private:
  std::stringstream GenOpHeaderStream(const OpDescPtr &op, const std::vector<IrAttrInfo> &ir_and_dts) {
    std::stringstream h_stream;

    // 生成头文件头部（版权信息、保护宏、包含文件等）
    GenPerOpHHead(op->GetType(), h_stream);

    // 生成输出结构体定义（如果需要）
    GenOutputStructIfNeeded(op, h_stream);

    // 生成完整函数声明
    auto declare = GenDeclaration(op, ir_and_dts);
    h_stream << declare << ";" << std::endl;

    // 生成头文件尾部
    GenPerOpHTail(h_stream);

    return h_stream;
  }

  static std::stringstream GenOpCCStream(const OpDescPtr &op, const std::vector<IrAttrInfo> &ir_and_dts) {
    std::stringstream cc_stream;

    // 生成CC文件头部（版权信息、包含文件）
    GenPerOpCcHead(op->GetType(), cc_stream);

    // 生成函数体
    GenOpFunctionBody(op, ir_and_dts, cc_stream);

    // 生成CC文件尾部
    GenPerOpCcTail(cc_stream);

    return cc_stream;
  }

  static void GenOutputStructIfNeeded(const OpDescPtr &op, std::stringstream &h_stream) {
    switch (GetOutputType(op)) {
      case OutputType::kMultiOutput:
        h_stream << std::endl << GenOutputStructDef(op) << std::endl;
        break;
      case OutputType::kNoOutput:
        h_stream << std::endl << GenNoOutputComment(op) << std::endl;
        break;
      default:
        break;
    }
  }

  static void GenOpFunctionBody(const OpDescPtr &op, const std::vector<IrAttrInfo> &ir_and_dts,
                                std::stringstream &cc_stream) {
    auto declare = GenDeclaration(op, ir_and_dts);
    cc_stream << declare << " {" << std::endl;

    // 生成输入检查代码
    GenInputValidationCode(op, cc_stream);

    // 生成节点构建代码
    GenNodeConstruction(op, ir_and_dts, cc_stream);

    // 生成边连接代码
    GenLinkEdges(op, cc_stream);

    // 生成返回值代码
    GenReturn(op, cc_stream);

    cc_stream << "}" << std::endl;
  }

  static void GenInputValidationCode(const OpDescPtr &op, std::stringstream &cc_stream) {
    if (op->GetIrInputs().empty()) {
      GenInputsCheckForNoIrInputs(cc_stream, op);
    } else {
      GenInputsCheck(op, cc_stream);
    }
  }

  std::string MakeGuardFromModule() const {
    return ge::es::MakeGuardFromModule(module_name_, h_guard_prefix_);
  }

  std::string MakeGuardFromOp(const std::string &op_type) {
    return ge::es::MakeGuardFromOp(op_type, h_guard_prefix_);
  }

  void GenPerOpHHead(const std::string &op_type, std::stringstream &ss) {
    GenCopyright(ss);
    ss << "\n#ifndef " << MakeGuardFromOp(op_type) << "\n";
    ss << "#define " << MakeGuardFromOp(op_type) << "\n";
    ss << "#include \"esb_funcs.h\"\n";
    ss << "#include <stdint.h>\n";
    ss << "#include \"graph/types.h\"\n";
    ss << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n";
  }
  static void GenPerOpHTail(std::stringstream &ss) {
    ss << "#ifdef __cplusplus\n}\n#endif\n";
    ss << "#endif\n";
  }
  static void GenPerOpCcHead(const std::string &op_type, std::stringstream &ss) {
    GenCopyright(ss);
    ss << "\n#include \"" << PerOpHeaderFileName(op_type) << "\"\n";
    ss << "#include \"es_c_graph_builder.h\"\n";
    ss << "#include \"compliant_node_builder.h\"\n";
    ss << "#include \"utils/extern_math_util.h\"\n\n";
    ss << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n";
  }
  static void GenPerOpCcTail(std::stringstream &ss) {
    ss << "#ifdef __cplusplus\n}\n#endif\n";
  }
  /**
   * 函数定义：EsTensor *Es<OpType>(<all_inputs>, <all_required_attrs>, <all_optional_attrs>)
   * @param op
   * @param ir_and_dts
   * @return
   */
  static std::string GenDeclaration(const OpDescPtr &op, const std::vector<IrAttrInfo> &ir_and_dts) {
    std::stringstream ss;

    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        ss << "EsCTensorHolder *";
        break;
      case OutputType::kMultiOutput:
        ss << OutputStructName(op) << ' ';
        break;
    }
    ss << FuncName(op->GetType()) + "(";

    bool first = true;
    for (const auto &in : op->GetIrInputs()) {
      if (first) {
        first = false;
      } else {
        ss << ", ";
      }
      if (in.second == kIrInputRequired || in.second == kIrInputOptional) {
        ss << "EsCTensorHolder *" << InName(in.first);
      } else {
        ss << "EsCTensorHolder **" << InName(in.first) << ", int64_t " << InName(in.first) << "_num";
      }
    }
    if (first) {  // no inputs
      ss << "EsCGraphBuilder *owner_graph_builder";
    }

    for (const auto &attr : ir_and_dts) {
      ss << ", ";
      ss << GetAttrDeclaration(attr);
    }

    ss << ")";
    return ss.str();
  }

  static std::string GetAttrDeclaration(const IrAttrInfo &attr) {
    if (attr.type_info.is_list_type) {
      return attr.type_info.c_api_type + AttrName(attr.name) + ", int64_t " + AttrName(attr.name) + "_num";
    } else {
      return attr.type_info.c_api_type + AttrName(attr.name);
    }
  }

  static std::string GenOutputStructDef(const OpDescPtr &op) {
    std::stringstream ss;
    ss << "typedef struct {" << std::endl;
    for (const auto &ir_out : op->GetIrOutputs()) {
      if (ir_out.second == kIrOutputDynamic) {
        throw std::runtime_error("Does not support op with dynamic output");
      }
      ss << "  EsCTensorHolder *" << OutName(ir_out.first) << ";" << std::endl;
    }
    ss << "} " << OutputStructName(op) << ";";
    return ss.str();
  }
  static void GenInputsCheckForNoIrInputs(std::stringstream &css, const OpDescPtr &op) {
    css << "  if (owner_graph_builder == nullptr) {" << std::endl;
    GenErrorReturn(op, css);
    css << "  }" << std::endl;
    css << "  auto &builder = *owner_graph_builder;" << std::endl;
    css << "  auto ge_graph = builder.GetGraph();" << std::endl;
    css << std::endl;
  }
  static std::string GenNoOutputComment(const OpDescPtr &op) {
    return "// " + op->GetType() +
           " does not produce an output, so the returned EsTensor cannot be used to connect edges.";
  }

  // 辅助函数：根据输出类型生成错误返回值
  static void GenErrorReturn(const OpDescPtr &op, std::stringstream &css, const std::string &indent = kIndentFour) {
    if (GetOutputType(op) == OutputType::kMultiOutput) {
      css << indent << "return " << OutputStructName(op) << "{};" << std::endl;
    } else {
      css << indent << "return nullptr;" << std::endl;
    }
  }

  class IndexCalculator {
   public:
    std::string Index() {
      std::stringstream index;
      index << index_++;
      for (const auto &name : dynamic_num_names_) {
        index << " + " << name;
      }
      return index.str();
    }
    std::string DynamicIndex(const std::string &num_name, const char *relative_index) {
      std::stringstream index;
      index << index_;
      if (dynamic_num_names_set_.insert(num_name).second) {
        dynamic_num_names_.emplace_back(num_name);
      }
      for (const auto &name : dynamic_num_names_) {
        if (name == num_name) {
          continue;
        }
        index << " + " << name;
      }
      index << " + " << relative_index;
      return index.str();
    }

   private:
    int32_t index_ = 0;
    std::unordered_set<std::string> dynamic_num_names_set_;
    std::vector<std::string> dynamic_num_names_;
  };

  static void GenInputsCheck(const OpDescPtr &op, std::stringstream &css) {
    std::string non_null_tensor_name;
    for (const auto &in : op->GetIrInputs()) {
      if (in.second == kIrInputRequired) {
        css << "  if (" << InName(in.first) << " == nullptr) {" << std::endl;
        GenErrorReturn(op, css);
        css << "  }" << std::endl;
        if (non_null_tensor_name.empty()) {
          non_null_tensor_name = InName(in.first);
        }
      } else if (in.second == kIrInputDynamic) {
        css << "  if (!ge::IntegerChecker<int32_t>::Compat(" << InName(in.first) << "_num)) {" << std::endl;
        GenErrorReturn(op, css);
        css << "  }" << std::endl;
      }
    }

    // 找到一个非空的`graph`，用于后续的`AddNode`操作
    if (non_null_tensor_name.empty()) {
      css << "  EsCTensorHolder *non_null_in = nullptr;" << std::endl;
      for (const auto &in : op->GetIrInputs()) {
        if (in.second == kIrInputOptional) {
          css << "  if (non_null_in == nullptr) {" << std::endl;
          css << "    non_null_in = " << InName(in.first) << ";" << std::endl;
          css << "  }" << std::endl;
        } else if (in.second == kIrInputDynamic) {
          css << "  if (non_null_in == nullptr) {" << std::endl;
          css << "    for (int64_t i = 0; i < " << InName(in.first) << "_num; ++i) {" << std::endl;
          css << "      if (" << InName(in.first) << "[i] != nullptr) {" << std::endl;
          css << "        non_null_in = " << InName(in.first) << "[i];" << std::endl;
          css << "        break;" << std::endl;
          css << "      }" << std::endl;
          css << "    }" << std::endl;
          css << "  }" << std::endl;
        }
        css << "  if (non_null_in == nullptr) {" << std::endl;
        GenErrorReturn(op, css);
        css << "  }" << std::endl;
        non_null_tensor_name = "non_null_in";
      }
    }
    css << "  auto &builder = " << non_null_tensor_name << "->GetOwnerBuilder();" << std::endl;
    css << "  auto ge_graph = builder.GetGraph();" << std::endl;
    css << std::endl;
  }
  static const char *IrInputTypeToString(IrInputType type) {
    switch (type) {
      case kIrInputRequired:
        return "ge::CompliantNodeBuilder::kEsIrInputRequired";
      case kIrInputOptional:
        return "ge::CompliantNodeBuilder::kEsIrInputOptional";
      case kIrInputDynamic:
        return "ge::CompliantNodeBuilder::kEsIrInputDynamic";
      default:
        throw std::invalid_argument("Invalid Ir input type");
    }
  }
  static const char *IrOutputTypeToString(IrOutputType type) {
    switch (type) {
      case kIrOutputRequired:
        return "ge::CompliantNodeBuilder::kEsIrOutputRequired";
      case kIrOutputDynamic:
        return "ge::CompliantNodeBuilder::kEsIrOutputDynamic";
      default:
        throw std::invalid_argument("Invalid Ir output type");
    }
  }
  static std::string GenAttrValueInit(const IrAttrInfo &attr) {
    std::stringstream ss;
    ss << "ge::CreateFrom(";
    if (strcmp(attr.type_info.c_api_type, "int64_t ") == 0) {
      ss << "static_cast<int64_t>(" << AttrName(attr.name) << ")";
    } else if (strcmp(attr.type_info.c_api_type, "float ") == 0) {
      ss << "static_cast<float>(" << AttrName(attr.name) << ")";
    } else if (strcmp(attr.type_info.c_api_type, "const char *") == 0) {
      ss << "ge::AscendString(" << AttrName(attr.name) << ")";
    } else if (strcmp(attr.type_info.c_api_type, "bool ") == 0) {
      ss << "static_cast<bool>(" << AttrName(attr.name) << ")";
    } else if (strcmp(attr.type_info.c_api_type, "ge::DataType ") == 0) {
      ss << "static_cast<ge::DataType>(" << AttrName(attr.name) << ")";
    } else if (strcmp(attr.type_info.c_api_type, "const int64_t *") == 0) {
      ss << "std::vector<int64_t>(" << AttrName(attr.name) << ", " << AttrName(attr.name) << " + "
         << AttrName(attr.name) << "_num)";
    } else if (strcmp(attr.type_info.c_api_type, "const float *") == 0) {
      ss << "std::vector<float>(" << AttrName(attr.name) << ", " << AttrName(attr.name) << " + " << AttrName(attr.name)
         << "_num)";
    } else if (strcmp(attr.type_info.c_api_type, "const bool *") == 0) {
      ss << "std::vector<bool>(" << AttrName(attr.name) << ", " << AttrName(attr.name) << " + " << AttrName(attr.name)
         << "_num)";
    } else {
      // 这里已经在代码生成的过程中了，出现不支持，只能中止当前op的代码生成
      // 在前面的流程中，应该已经完成了对不支持的类型的检查，抛出了NotSupportException
      throw std::runtime_error(std::string("Unsupported attr type: ") + attr.type_info.av_type + ", " +
                               attr.type_info.c_api_type);
    }
    ss << ")";
    return ss.str();
  }
  static void GenNodeConstruction(const OpDescPtr &op, const std::vector<IrAttrInfo> &ir_and_dts,
                                  std::stringstream &css) {
    css << "  auto node = ge::CompliantNodeBuilder(ge_graph).OpType(\"" << op->GetType() << "\")" << std::endl;
    css << "      .Name( builder.GenerateNodeName(\"" << op->GetType() << "\").GetString())" << std::endl;
    css << "      .IrDefInputs({" << std::endl;
    for (const auto &in : op->GetIrInputs()) {
      css << "          {\"" << in.first << "\", " << IrInputTypeToString(in.second) << ", \"\"}," << std::endl;
    }
    css << "      })" << std::endl;
    css << "      .IrDefOutputs({" << std::endl;
    for (const auto &out : op->GetIrOutputs()) {
      css << "          {\"" << out.first << "\", " << IrOutputTypeToString(out.second) << ", \"\"}," << std::endl;
    }
    css << "      })" << std::endl;
    css << "      .IrDefAttrs({" << std::endl;
    for (const auto &attr : ir_and_dts) {
      css << "          {" << std::endl;
      css << "              \"" << attr.name << "\"," << std::endl;
      css << "              " << attr.GetRequiredString() << "," << std::endl;
      css << "              \"" << attr.type_info.av_type << "\"," << std::endl;
      css << "              " << GenAttrValueInit(attr) << std::endl;
      css << "          }," << std::endl;
    }
    css << "      })" << std::endl;
    for (const auto &in : op->GetIrInputs()) {
      if (in.second == kIrInputDynamic) {
        css << "      .InstanceDynamicInputNum(\"" << in.first << "\", static_cast<int32_t>(" << InName(in.first)
            << "_num))" << std::endl;
      }
    }
    css << "      .Build();" << std::endl;
    css << std::endl;
  }
  static void GenLinkEdges(const OpDescPtr &op, std::stringstream &css) {
    IndexCalculator input_index;
    for (size_t i = 0U; i < op->GetIrInputsSize(); ++i) {
      const auto &in = op->GetIrInputs()[i];
      if (in.second == kIrInputOptional) {
        css << "  if (" << InName(in.first) << " != nullptr) {" << std::endl;
        css << "    if (ge_graph->AddDataEdge(" << InName(in.first) << "->GetProducer(), " << InName(in.first)
            << "->GetOutIndex(), "
            << "node, " << input_index.Index() << ") != ge::GRAPH_SUCCESS) {" << std::endl;
        GenErrorReturn(op, css, kIndentSix);
        css << "    }" << std::endl;
        css << "  }" << std::endl;
      } else if (in.second == kIrInputDynamic) {
        std::string one_name = "one_" + in.first;
        std::string num_name = InName(in.first) + "_num";
        css << "  if ((" << InName(in.first) << " != nullptr) && (" << num_name << " > 0)) {" << std::endl;
        css << "    for (int64_t i = 0; i < " << num_name << "; ++i) {" << std::endl;
        css << "      auto " << one_name << " = " << InName(in.first) << "[i];" << std::endl;
        css << "      if (" << one_name << " == nullptr) {" << std::endl;
        GenErrorReturn(op, css, kIndentEight);
        css << "      }" << std::endl;
        css << "      if (ge_graph->AddDataEdge(" << one_name << "->GetProducer(), " << one_name << "->GetOutIndex(), "
            << "node, " << input_index.DynamicIndex(num_name, "i") << ") != ge::GRAPH_SUCCESS) {" << std::endl;
        GenErrorReturn(op, css, kIndentEight);
        css << "      }" << std::endl;
        css << "    }" << std::endl;
        css << "  }" << std::endl;
      } else {
        css << "  if (ge_graph->AddDataEdge(" << InName(in.first) << "->GetProducer(), " << InName(in.first)
            << "->GetOutIndex(), "
            << "node, " << input_index.Index() << ") != ge::GRAPH_SUCCESS) {" << std::endl;
        GenErrorReturn(op, css);
        css << "  }" << std::endl;
      }
    }
  }
  static void GenReturn(const OpDescPtr &op, std::stringstream &css) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
        css << "  return builder.GetTensorHolderFromNode(std::move(node), -1);" << std::endl;
        break;
      case OutputType::kOneOutput:
        css << "  return builder.GetTensorHolderFromNode(std::move(node), 0);" << std::endl;
        break;
      case OutputType::kMultiOutput: {
        css << "  return " << OutputStructName(op) << "{" << std::endl;
        auto &ir_outputs = op->GetIrOutputs();
        for (size_t i = 0U; i < ir_outputs.size(); ++i) {
          const auto &out = ir_outputs[i];
          if (out.second == kIrOutputDynamic) {
            throw std::runtime_error("Does not support op with dynamic output");
          }
          css << "      builder.GetTensorHolderFromNode(node, " << i << ")," << std::endl;
        }
        css << "};" << std::endl;
        break;
      }
    }
  }

 private:
  std::stringstream hss_;
  std::unordered_map<std::string, std::stringstream> op_type_to_hss_;
  std::unordered_map<std::string, std::stringstream> op_type_to_css_;
  std::string module_name_{};
  std::string h_guard_prefix_{};
};
}  // namespace es
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_C_GENERATOR_H_
