/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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
#include "generator.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "ascir_registry.h"
namespace ascir {
namespace {
const char *GetPureFileName(const char *path) {
  auto name = std::strrchr(path, '/');
  if (name == nullptr) {
    name = path;
  } else {
    ++name;
  }
  return name;
}

void GenAscIr(const AscIrDef &def, std::stringstream &ss) {
  if (def.attr_defs.empty()) {
    ss << "REG_OPS(" << def.type << ")" << std::endl;
  } else {
    ss << "REG_OPS_WITH_ATTR(" << def.type << ")" << std::endl;
  }

  // generate attr definitions
  const auto &attr_defs = def.attr_defs;
  if (!attr_defs.empty()) {
    ss << "  OPS_ATTR_NAME_START()" << std::endl;
    for (const auto &attr_def : attr_defs) {
      ss << "    OPS_ATTR_NAME(" << attr_def.name << ")" << std::endl;
    }
    ss << "  OPS_ATTR_NAME_END()" << std::endl;

    for (const auto &attr_def : attr_defs) {
      ss << "  OPS_ATTR(" << attr_def.name << ", " << attr_def.asc_ir_type << ")" << std::endl;
    }
  }

  // generate input output definitions
  const auto &input_defs = def.input_defs;
  for (size_t i = 0UL; i < input_defs.size(); ++i) {
    ss << "  OPS_INPUT(" << i << ", " << input_defs[i] << ")" << std::endl;
  }

  const auto &output_defs = def.output_defs;
  for (size_t i = 0UL; i < output_defs.size(); ++i) {
    ss << "  OPS_OUTPUT(" << i << ", " << output_defs[i] << ")" << std::endl;
  }

  ss << "END_OPS(" << def.type << ")" << std::endl;
}

void GenGeIr(const AscIrDef &def, std::stringstream &ss) {
  ss << "REG_OP(" << def.type << ")" << std::endl;

  const auto &attr_defs = def.attr_defs;
  if (!attr_defs.empty()) {
    for (const auto &attr_def : attr_defs) {
      ss << "    .REQUIRED_ATTR(" << attr_def.name << ", " << attr_def.ge_ir_type << ")" << std::endl;
    }
  }

  const auto &input_defs = def.input_defs;
  for (const auto &input_def : input_defs) {
    ss << "    .INPUT(" << input_def << ", TensorType::ALL())" << std::endl;
  }

  const auto &output_defs = def.output_defs;
  for (const auto &output_def : output_defs) {
    ss << "    .OUTPUT(" << output_def << ", TensorType::ALL())" << std::endl;
  }

  ss << ".OP_END_FACTORY_REG(" << def.type << ")" << std::endl;
}

class FunctionGenerator {
 public:
  explicit FunctionGenerator(const AscIrDef &def) : def_(def) {}
  virtual ~FunctionGenerator() = default;

  virtual void Gen(std::stringstream &ss) const {
    GenDefinition(ss);

    GenInstantiation(ss);
    ss << std::endl;

    if (GenConnectInputs(ss)) {
      ss << std::endl;
    }

    if (GenAttrAssignment(ss)) {
      ss << std::endl;
    }

    GenSchedInfo(ss);
    ss << std::endl;

    if (GenOutputsAssignment(ss)) {
      ss << std::endl;
    }

    GenPaddingAxis(ss);
    ss << std::endl;

    GenReturn(ss);
  }

  virtual void GenDefinition(std::stringstream &ss) const;
  virtual void GenInstantiation(std::stringstream &ss) const;
  virtual bool GenConnectInputs(std::stringstream &ss) const;
  virtual bool GenAttrAssignment(std::stringstream &ss) const;
  virtual void GenSchedInfo(std::stringstream &ss) const {
    ss << "  op.attr.sched.exec_order = GenNextExecId(op);" << std::endl;
    ss << "  SET_SCHED_AXIS_IF_IN_CONTEXT();" << std::endl;
  }
  virtual bool GenOutputsAssignment(std::stringstream &ss) const {
    bool generated = false;

    // generate infer data type code
    if (def_.infer_data_type_generator != nullptr) {
      generated = true;
      def_.infer_data_type_generator(def_, ss);
    }
    if (def_.infer_view_generator != nullptr) {
      generated = true;
      def_.infer_view_generator(def_, ss);
    }
    return generated;
  }
  virtual void GenPaddingAxis(std::stringstream &ss) const {
    for (const auto &name : def_.output_defs) {
      ss << "  THROW(PadOutputViewToSched(op." << name << "));" << std::endl;
    }
  }
  virtual void GenReturn(std::stringstream &ss) const {
    if (def_.output_defs.empty()) {
      ss << "  return op;" << std::endl;
    } else if (def_.output_defs.size() == 1U) {
      ss << "  return op." << def_.output_defs[0U] << ";" << std::endl;
    } else {
      ss << "  return std::make_tuple(";
      for (size_t i = 0; i < def_.output_defs.size(); ++i) {
        if (i == 0) {
          ss << "op." << def_.output_defs[i];
        } else {
          ss << " ,op." << def_.output_defs[i];
        }
      }
      ss << ");" << std::endl;
    }
    ss << "}" << std::endl;
  }

 protected:
  const AscIrDef &def_;
};
void ascir::FunctionGenerator::GenDefinition(std::stringstream &ss) const {
  const std::vector<std::string> *input_defs;
  std::vector<std::string> empty_input_defs;

  if (def_.start_node) {
    // todo 由于历史原因，start_node（例如Data）仍然带有输入定义，但是这种输入实际是不连边的。
    //      但是为了最小化修改，当前先不修改Data的定义，后续需要做调整，对与StartNode类型，不定义输入，
    //      或者认为没有输入的op就是start node，在定义IR时不需要再显式指定start node标记
    input_defs = &empty_input_defs;
  } else {
    input_defs = &def_.input_defs;
  }

  // template <const int I1, const int I2>
  if (!input_defs->empty()) {
    ss << "template <";
    for (size_t i = 0UL; i < input_defs->size(); ++i) {
      if (i > 0UL) {
        ss << ", ";
      }
      ss << "const int I" << i;
    }
    ss << ">" << std::endl;
  } else {
    ss << "inline ";
  }

  // ascir::ops::OpType OpType(const char *name, const OperatorOutput<IndexN> &x_in, ...) {
  ss << "auto "<< def_.type << "(const char *name";
  if (!input_defs->empty()) {
    for (size_t i = 0UL; i < input_defs->size(); ++i) {
      const auto &input_def = input_defs->at(i);
      ss << ", const OperatorOutput<I" << i << "> &" << input_def << "_in";
    }
  } else {
    ss << ", ascir::Graph &graph";
  }

  for (const auto &attr_def : def_.attr_defs) {
    ss << ", const " << attr_def.asc_ir_type << " &" << attr_def.name;
  }
  ss << ") {" << std::endl;
}
void ascir::FunctionGenerator::GenInstantiation(std::stringstream &ss) const {
  ss << "  const auto &op_ptr = std::make_shared<ascir::ops::" << def_.type << ">(name);" << std::endl;
  ss << "  auto &op = *op_ptr;" << std::endl;
  ss << "  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);" << std::endl;
  ss << "  desc->SetExtAttr(RELATED_OP, op_ptr);" << std::endl;
  if (def_.start_node) {
    ss << "  graph.AddNode(op);" << std::endl;
  } else {
    ss << "  AddToGraphFollowOp(*(" << def_.input_defs[0] << "_in.__op), op);" << std::endl;
  }
}
bool ascir::FunctionGenerator::GenConnectInputs(std::stringstream &ss) const {
  // todo 这里与GenFunctionDefinition同理，后续删除
  if (def_.start_node) {
    return false;
  }
  if (!def_.input_defs.empty()) {
    for (const auto &input_def : def_.input_defs) {
      ss << "  op." << input_def << " = " << input_def << "_in;" << std::endl;
    }
  }
  return !def_.input_defs.empty();
}
bool ascir::FunctionGenerator::GenAttrAssignment(std::stringstream &ss) const {
  if (!def_.attr_defs.empty()) {
    for (const auto &attr_def : def_.attr_defs) {
      ss << "  op." << attr_def.name << " = " << attr_def.name << ';' << std::endl;
    }
  }
  return !def_.attr_defs.empty();
}
bool IsConstantType(const std::string &node_type) {
  return node_type == "Constant";
}
class StartNodeFuncGenerator : public FunctionGenerator {
 public:
  explicit StartNodeFuncGenerator(const AscIrDef &def) : FunctionGenerator(def) {}
  void Gen(std::stringstream &ss) const override {
    if (!def_.start_node || def_.output_defs.size() != 1UL) {
      return;
    }
    FunctionGenerator::Gen(ss);
  }
  void GenDefinition(std::stringstream &ss) const override {
    // inline ascir::ops::OpType OpType
    ss << "inline "
       << "auto" << ' ' << def_.type << "(const char *name, ascir::Graph &graph, ge::DataType dt"
       << ", const std::vector<ascir::AxisId> &axes"
       << ", const std::vector<ascir::SizeExpr> &repeats"
       << ", const std::vector<ascir::SizeExpr> &strides";

    for (const auto &attr_def : def_.attr_defs) {
      ss << ", const " << attr_def.asc_ir_type << " &" << attr_def.name;
    }
    ss << ") {" << std::endl;
  }
  bool GenOutputsAssignment(std::stringstream &ss) const override {
    const auto &output_name = def_.output_defs[0];
    ss << "  op." << output_name << ".dtype = dt;" << std::endl;
    ss << "  op." << output_name << ".axis = axes;" << std::endl;
    ss << "  op." << output_name << ".repeats = repeats;" << std::endl;
    ss << "  op." << output_name << ".strides = strides;" << std::endl;
    return true;
  }
};

class ContiguousStartNodeFuncGenerator : FunctionGenerator {
 public:
  explicit ContiguousStartNodeFuncGenerator(const AscIrDef &def) : FunctionGenerator(def) {}
  void Gen(std::stringstream &ss) const override {
    if (!def_.start_node || def_.output_defs.size() != 1UL) {
      return;
    }
    FunctionGenerator::Gen(ss);
  }
  void GenDefinition(std::stringstream &ss) const override {
    ss << "inline "
       << "auto" << " Contiguous" << def_.type
       << "(const char *name, ascir::Graph &graph, ge::DataType dt"
       << ", const std::vector<ascir::Axis> &axes";

    for (const auto &attr_def : def_.attr_defs) {
      ss << ", const " << attr_def.asc_ir_type << " &" << attr_def.name;
    }
    ss << ") {" << std::endl;
  }
  bool GenOutputsAssignment(std::stringstream &ss) const override {
    const auto &output_name = def_.output_defs[0];
    ss << "  op." << output_name << ".dtype = dt;" << std::endl;
    ss << "  op." << output_name << ".SetContiguousView(axes);" << std::endl;
    return true;
  }
};

class ConstantStartNodeGenerator : public FunctionGenerator {
 public:
  explicit ConstantStartNodeGenerator(const AscIrDef &def) : FunctionGenerator(def) {}
  void Gen(std::stringstream &ss) const override {
    ss << R"(
inline ascir::ops::Constant Constant(const char *name, ascir::Graph &graph, const ge::Tensor &value) {
  const auto &op_ptr = std::make_shared<ascir::ops::Constant>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);
  graph.AddNode(op);
  op.value = value;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(value.GetDataType());

  THROW(PadOutputViewToSched(op.y));

  return op.y;
}

template<typename T>
struct TypeWrapper {
  using type = T;
};
using GeDataTypeInCpp = std::variant<float, int8_t, int32_t, uint8_t, int16_t, uint16_t, uint32_t, int64_t, uint64_t, double, bool>;
constexpr auto GeTypeMappings = std::make_tuple(
    std::make_pair(TypeWrapper<float>{}, ge::DT_FLOAT),
    std::make_pair(TypeWrapper<int8_t>{}, ge::DT_INT8),
    std::make_pair(TypeWrapper<int32_t>{}, ge::DT_INT32),
    std::make_pair(TypeWrapper<uint8_t>{}, ge::DT_UINT8),
    std::make_pair(TypeWrapper<int16_t>{}, ge::DT_INT16),
    std::make_pair(TypeWrapper<uint16_t>{}, ge::DT_UINT16),
    std::make_pair(TypeWrapper<uint32_t>{}, ge::DT_UINT32),
    std::make_pair(TypeWrapper<int64_t>{}, ge::DT_INT64),
    std::make_pair(TypeWrapper<uint64_t>{}, ge::DT_UINT64),
    std::make_pair(TypeWrapper<double>{}, ge::DT_DOUBLE),
    std::make_pair(TypeWrapper<bool>{}, ge::DT_BOOL)
);
template<typename T, typename = void>
struct is_stl_container : std::false_type {};
template<typename T>
struct is_stl_container<T, std::void_t<typename T::value_type>> : std::true_type {};

template<typename T, std::size_t Index=0>
constexpr inline ge::DataType CppToGeType() {
  if constexpr (is_stl_container<T>::value) {
    return CppToGeType<typename T::value_type>();
  }
  if constexpr (Index < std::tuple_size_v<decltype(GeTypeMappings)>) {
    constexpr auto &ge_type_pair = std::get<Index>(GeTypeMappings);
    if constexpr (std::is_same_v<T, typename decltype(ge_type_pair.first)::type>) {
      return ge_type_pair.second;
    }
    return CppToGeType<T, Index + 1>();
  }
  return ge::DT_UNDEFINED;
}
template<typename T>
size_t GetCppTypeSize() {
  if constexpr (is_stl_container<T>::value) {
    return GetCppTypeSize<typename T::value_type>();
  } else {
    return sizeof(T);
  }
}
template<typename T, ge::DataType DT=ge::DT_MAX>
inline ge::Tensor CreateTensor(const T &value) {
  ge::Tensor tensor_value;
  // c++ 17 constexpr 特性
  if constexpr (DT == ge::DT_MAX) {
    static_assert(CppToGeType<T>() != ge::DT_UNDEFINED);
    tensor_value.SetDataType(CppToGeType<T>());
  } else {
    tensor_value.SetDataType(DT);
  }
  if (GetCppTypeSize<T>() != static_cast<size_t>(ge::GetSizeByDataType(tensor_value.GetDataType()))) {
    throw std::invalid_argument("The size of CPP type not same with the ge type, you can use Constant<int16_t> to specify C++ type explicit");
  }
  if constexpr (is_stl_container<T>::value) {
    throw std::invalid_argument("Only support scalar tensor now");
    tensor_value.SetData(value.data(), GetCppTypeSize<T>() * value.size());
    tensor_value.SetShapeDimNum(1);
    tensor_value.SetShapeDim(0, value.size());
    tensor_value.SetOriginShapeDimNum(1);
    tensor_value.SetOriginShapeDim(0, value.size());
    tensor_value.SetFormat(ge::FORMAT_ND);
    tensor_value.SetOriginFormat(ge::FORMAT_ND);
  } else {
    tensor_value.SetData(static_cast<const uint8_t *>(static_cast<const void *>(&value)), GetCppTypeSize<T>());
    tensor_value.SetShapeDimNum(0);
    tensor_value.SetOriginShapeDimNum(0);
    tensor_value.SetFormat(ge::FORMAT_ND);
    tensor_value.SetOriginFormat(ge::FORMAT_ND);
  }
  return tensor_value;
}
template<typename T, ge::DataType DT=ge::DT_MAX>
inline ascir::ops::Constant Constant(const char *name, ascir::Graph &graph, const T &value) {
  return Constant(name, graph, CreateTensor<T, DT>(value));
}
)";
  }
};

void GetHeaderGuarderFromPath(const char *path, std::stringstream &ss) {
  auto name = GetPureFileName(path);

  ss << "ASCIR_OPS_";

  while (*name != '\0') {
    auto c = toupper(*name++);
    if (c < 'A' || c > 'Z') {
      ss << '_';
    } else {
      ss << (char)c;
    }
  }

  ss << '_';
}
}  // namespace

void GenAll(std::stringstream &ss) {
  std::stringstream ss_asc_ir;
  std::stringstream ss_ge_ir;

  ss << R"(#include "ascir_ops_utils.h")" << std::endl << std::endl;
  ss << R"(#include "cg_utils.h")" << std::endl << std::endl;
  ss << "#include <variant>" << std::endl;
  ss << "#include <type_traits>" << std::endl;
  ss << "#include <tuple>" << std::endl << std::endl;

  std::map<std::pair<std::string, int64_t>, AscIrDef> ordered_keys_to_def;
  for (const auto &type_and_def : AscirRegistry::GetInstance().GetAll()) {
    ordered_keys_to_def[std::make_pair(type_and_def.second.file_path, type_and_def.second.line)] = type_and_def.second;
  }

  for (const auto &key_and_def : ordered_keys_to_def) {
    ss << "// Defined at " << GetPureFileName(key_and_def.second.file_path.c_str()) << ':' << key_and_def.second.line
       << std::endl;

    ss << "namespace ge {" << std::endl;
    GenGeIr(key_and_def.second, ss);
    ss << "}" << std::endl;  // namespace ge

    ss << "namespace ascir {" << std::endl;
    ss << "namespace ops {" << std::endl;
    GenAscIr(key_and_def.second, ss);
    ss << "}" << std::endl;               // namespace ops
    ss << "}" << std::endl << std::endl;  // namespace ascir
  }

  ss << "namespace ascir {" << std::endl;
  ss << "namespace cg {" << std::endl;
  for (const auto &key_and_def : ordered_keys_to_def) {
      FunctionGenerator(key_and_def.second).Gen(ss);
      StartNodeFuncGenerator(key_and_def.second).Gen(ss);
      ContiguousStartNodeFuncGenerator(key_and_def.second).Gen(ss);
  }
  ss << "}" << std::endl;               // namespace cg
  ss << "}" << std::endl << std::endl;  // namespace ascir
}

void GenHeaderFileToStream(const char *path, std::stringstream &ss) {
  std::stringstream ss_header_guarder;
  GetHeaderGuarderFromPath(path, ss_header_guarder);
  auto guarder = ss_header_guarder.str();

  ss << "// Generated from asc-ir definition files, "
        "any modification made to this file may be overwritten after compile."
     << std::endl;
  ss << "// If you want to add self-defined asc-ir, please create a seperated header file." << std::endl;
  ss << "#ifndef " << guarder << std::endl;
  ss << "#define " << guarder << std::endl << std::endl;

  GenAll(ss);

  ss << "#endif  // " << guarder << std::endl;
}

int GenHeaderFile(const char *path) {
  std::stringstream ss;
  GenHeaderFileToStream(path, ss);
  std::ofstream fs(path);
  if (!fs) {
    return -1;
  }
  fs << ss.str();
  fs.close();
  return 0;
}

void PreventLinkerOptimizeForAscIrGenerator() {
  GenHeaderFile("::memory::");
}
}  // namespace ascir
