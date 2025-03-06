#include "codegen_kernel.h"

#include <sstream>

#include "attr_utils.h"
#include "ascir_ops.h"
#include "codegen_common.h"
#include "ascir_ops_utils.h"
#include "ascgen_log.h"
#include "graph/ascend_ir/utils/asc_tensor_utils.h"

using namespace std;
using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;

constexpr size_t kSingleAxisSize = 1U;
constexpr size_t kDoubleAxisSize = 2U;
constexpr size_t kAxisIndex0 = 0U;
constexpr size_t kAxisIndex1 = 1U;
constexpr uint64_t kStrideOne = 1U;

std::ostream& operator<<(std::ostream &os, const Code &code) {
  return os << code.Str();
}

Type::Type(const string& name) : name(name) {}

std::string Type::Str() const {
  return name;
}

Variable::Variable(const Type &type, const string &name) : type(type), name(name) {}

std::string Variable::Str() const {
  return name;
}

std::string Variable::AsArg() const {
  stringstream ss;
  ss << this->type << " " << this->name;
  return ss.str();
}

std::string Variable::Define(std::string &&init, bool define_const) const {
    std::stringstream ss;
    if (define_const) {
      ss << "const ";
    }

    if (init.empty()) {
      ss << type << " " << name << ";";
    } else {
      ss << type << " " << name << " = " << std::move(init) << ";";
    }
    return ss.str();
}

std::string Variable::DefineConstReciprocal() const {
  std::stringstream ss;
  ss << "const " << type << " " << name << "_recip" << " = (" << type << ")((float)1.0 / (float)" << name << ");";
  return ss.str();
}

Axis::Axis(const ascir::Axis& axis)
    : ascir::Axis(axis), Variable(Int_t, axis.name), loop_size(Variable(Int_t, axis.name + "_loop_size")),
      elem_size(axis.name + "_elem_size"),
      actual_size(axis.name + "_actual_size"),
      axis_size(axis.name + "_axis_size"),
      tail_size(axis.name + "_tail_size"),
      size_expr(ge::Symbol(axis.size.Str().get())) {}

const std::string &Tensor::DtypeName(ge::DataType dtype) {
  static const std::string type_names[] = {
    [ge::DT_FLOAT] = "float" ,
    [ge::DT_FLOAT16] = "half" ,
    [ge::DT_INT8] = "int8_t" ,
    [ge::DT_INT32] = "int32_t" ,
    [ge::DT_UINT8] = "uint8_t" ,
    "",
    [ge::DT_INT16] = "int16_t" ,
    [ge::DT_UINT16] = "uint16_t" ,
    [ge::DT_UINT32] = "uint32_t" ,
    [ge::DT_INT64] = "int64_t" ,
    [ge::DT_UINT64] = "uint64_t" ,
    [ge::DT_DOUBLE] = "" ,
    [ge::DT_BOOL] = "uint8_t" ,
    [ge::DT_STRING] = "" ,
    [ge::DT_DUAL_SUB_INT8] = "" ,
    [ge::DT_DUAL_SUB_UINT8] = "" ,
    [ge::DT_COMPLEX64] = "" ,
    [ge::DT_COMPLEX128] = "" ,
    [ge::DT_QINT8] = "" ,
    [ge::DT_QINT16] = "" ,
    [ge::DT_QINT32] = "" ,
    [ge::DT_QUINT8] = "" ,
    [ge::DT_QUINT16] = "" ,
    [ge::DT_RESOURCE] = "" ,
    [ge::DT_STRING_REF] = "" ,
    [ge::DT_DUAL] = "" ,
    [ge::DT_VARIANT] = "" ,
    [ge::DT_BF16] = "" ,
    [ge::DT_UNDEFINED] = "" ,
    [ge::DT_INT4] = "" ,
    [ge::DT_UINT1] = "" ,
    [ge::DT_INT2] = "" ,
    [ge::DT_UINT2] = "" ,
    [ge::DT_COMPLEX32] = "" ,
  };

  if (dtype >= sizeof(type_names) / sizeof(type_names[0]) || type_names[dtype] == "") {
      ERROR_PRINT("Codegen unsupported data type:%d", static_cast<int32_t>(dtype));
      throw std::runtime_error("Unsupported data type");
  }

  return type_names[dtype];
}

const Type Tensor::GlobalTensorTypes(ge::DataType dtype) {
  return Type("GlobalTensor<" + DtypeName(dtype) + ">");
}

const Type Tensor::LocalTensorTypes(ge::DataType dtype) {
  return Type("LocalTensor<" + DtypeName(dtype) + ">");
}

Tensor::Tensor(const ascir::TensorAttr &tensor, const std::string &name)
    : Variable(tensor.attr.mem.alloc_type == ge::AllocType::kAllocTypeGlobal ? GlobalTensorTypes(tensor.attr.dtype) :
               (ge::ascir::AscTensorUtils::IsConstTensor(tensor)) ? Type(DtypeName(tensor.attr.dtype)) :
                                                                  LocalTensorTypes(tensor.attr.dtype),
               name.empty() ? "t" + to_string(tensor.attr.mem.tensor_id) : name),
      id(tensor.attr.mem.tensor_id),
      dtype(tensor.attr.dtype),
      alloc_type(tensor.attr.mem.alloc_type),
      position(tensor.attr.mem.position),
      axis(tensor.attr.axis),
      vectorized_axis(tensor.attr.vectorized_axis),
      axis_size(tensor.attr.repeats),
      axis_strides(tensor.attr.strides),
      vectorized_strides(tensor.attr.vectorized_strides),
      que_id(tensor.attr.que.id),
      buf_id(tensor.attr.buf.id),
      size(this->name + "_size"),
      actual_size(this->name + "_actual_size"),
      que_depth(this->name + "_que_depth"),
      que_buf_num(this->name + "_que_buf_num"),
      const_value(0),
      const_value_expr(ge::Symbol(0)),
      que_depth_value(tensor.attr.que.depth),
      que_buf_num_value(tensor.attr.que.buf_num),
      merge_scope(tensor.attr.opt.merge_scope),
      is_constant(ge::ascir::AscTensorUtils::IsConstTensor(tensor)) {
  for (auto vec_axis : this->vectorized_axis) {
    auto pos = std::find(this->axis.begin(), this->axis.end(), vec_axis);
    if (pos == this->axis.end()) {
      ERROR_PRINT("Codegen vectorized axis[%ld] not found", vec_axis);
      throw std::runtime_error("Vectorized axis " + to_string(vec_axis) + " not found.");
    }

    this->vectorized_axis_pos.push_back(pos - this->axis.begin());
  }
}

Tensor::Tensor(const ascir::TensorAttr& tensor, const ascir::SizeExpr& value, const std::string& name)
    : Tensor(tensor, name) {
  this->const_value_expr = value;
  this->is_constant = true;
}

Tensor::Tensor(const ascir::TensorAttr& tensor, const float value, const std::string& name)
    : Tensor(tensor, name) {
  this->const_value = value;
  this->is_constant = true;
}

std::string Tensor::SetGlobalBuffer(GM_ADDR global, const std::string &offset) const {
  std::stringstream ss;
  if (!offset.empty() && offset != "0") {
    ss << name << ".SetGlobalBuffer("
      << "(__gm__ " << DtypeName(this->dtype) << "*)(" << global << ") + (" << offset << "));";
  } else {
    ss << name << ".SetGlobalBuffer("
      << "(__gm__ " << DtypeName(this->dtype) << "*)" << global << ");";
  }
  return ss.str();
}

std::string codegen::PositionValue(ascir::Position position) {
  static std::unordered_map<size_t, std::string> positionValues = {
    {static_cast<size_t>(ge::Position::kPositionGM), "TPosition::GM"},
    {static_cast<size_t>(ge::Position::kPositionVecIn), "TPosition::VECIN"},
    {static_cast<size_t>(ge::Position::kPositionVecCalc), "TPosition::VECCALC"},
    {static_cast<size_t>(ge::Position::kPositionVecOut), "TPosition::VECOUT"}
  };

  auto it = positionValues.find(static_cast<size_t>(position));
  if (it == positionValues.end()) {
    ERROR_PRINT("Codegen position value[%d] invalid", static_cast<int32_t>(position));
    throw std::invalid_argument("Position value invalid " + to_string(static_cast<size_t>(position)));
  }

  return it->second;
}

MergeScope::MergeScope(ascir::MergeScopeId id, ascir::Position position)
    : id(id),
      position(position),
      size("m" + to_string(id) + "_size"),
      depth("m" + to_string(id) + "_que_depth"),
      buf_num("m" + to_string(id) + "_que_buf_num") {}

TQue::TQue(ascir::QueId id, ascir::Position position)
    : Variable(Type("TQue<" + PositionValue(position) + ", " + "2>"), "q" + to_string(id)),
      id(id),
      position(position),
      size(this->name + "_size"),
      depth(this->name + "_depth"),
      buf_num(this->name + "_buf_num"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

std::string TQue::AllocBuf(bool with_define) const {
  stringstream ss;
  if (with_define) {
    ss << this->buf.AsArg();
  } else {
    ss << this->buf.Str();
  }
  ss << " = " << this->name << ".AllocTensor<uint8_t>();" << std::endl;
  return ss.str();
}

std::string TQue::FreeBuf() const {
  stringstream ss;
  ss << this->name << ".FreeTensor(" << this->buf << ");" << std::endl;
  return ss.str();
}

std::string TQue::EnqueBuf() const {
  stringstream ss;
  ss << this->name << ".EnQue(" << this->buf << ");" << std::endl;
  return ss.str();
}

std::string TQue::DequeBuf(bool is_unit_first) const {
  stringstream ss;
  if (is_unit_first) {
    ss << this->buf.AsArg() << " = " << this->name << ".DeQue<uint8_t>();" << std::endl;
  } else {
    ss << this->buf.name << " = " << this->name << ".DeQue<uint8_t>();" << std::endl;
  }
  return ss.str();
}

TBuf::TBuf(ascir::BufId id, const ascir::Position position)
    : Variable(Type("TBuf<" + PositionValue(position) + ">"), "b" + to_string(id)),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf"),
      id(id),
      position(position),
      size(this->name + "_size") {}

std::string TBuf::AllocBuf() const {
  stringstream ss;
  ss << this->buf.AsArg() << " = " << this->name << ".Get<uint8_t>();";
  return ss.str();
}

Tiler::Tiler(const std::string& tiling_data_type, const std::string &tiling_data_name)
    : tiling_data(Type{tiling_data_type}, tiling_data_name),
      block_dim("block_dim")
{}

std::string Tiler::Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                          const std::vector<ascir::SizeExpr> &strides) const {
  std::stringstream ss;
  bool is_first = true;

  for (auto iter = axis.begin(); iter!= axis.end(); ++iter) {
    bool is_from = false;
    for (auto ca: current_axis) {
      if (this->IsFrom(ca, *iter)) {
        is_from = true;
        break;
      }
    }

    if (!is_from) {
      continue;
    }

    if (is_first) {
      is_first = false;
    } else {
      ss << " + ";
    }

    auto stride = strides[iter - axis.begin()];
    if (stride == 0) {
      ss << "0";
    } else if (stride == 1) {
      ss << this->GetAxis(*iter);
    } else {
      ss << this->GetAxis(*iter) << " * " << this->Size(stride);
    }
  }

  if (is_first) {
    // Not axis in current_axis
    ss << "0";
  }
  return ss.str();
}

std::string Tiler::BlkNum(ge::DataType dtype, const ascir::SizeExpr &size) const {
  std::stringstream ss;
  ss << KernelUtils::BlkNum(dtype) << "(" << this->Size(size) << ")";
  return ss.str();
}

std::string Tiler::BlkNumDiff(ge::DataType dtype, const ascir::SizeExpr &size_a, const ascir::SizeExpr &size_b) const {
  std::stringstream ss;
  ss << KernelUtils::BlkNum(dtype) << "(" << this->Size(size_a) << " - " << this->Size(size_b) << ")";
  return ss.str();
}

std::string Tiler::TensorVectorizedOffset(const std::vector<ascir::AxisId> &current_axis, const Tensor &tensor) const {
  std::vector<ascir::AxisId> current_vectorized_axis;
  for (auto a : current_axis) {
    if (find(tensor.vectorized_axis.begin(), tensor.vectorized_axis.end(), a)!= tensor.vectorized_axis.end()) {
      current_vectorized_axis.emplace_back(a);
    }
  }
  return this->Offset(current_vectorized_axis, tensor.vectorized_axis, tensor.vectorized_strides);
}

std::string Tiler::Str() const {
  return tiling_data.Str();
}

void codegen::Tiler::AddSizeVar(ascir::SizeVar size) {
  std::string var_define;
  if (!(size.expr.IsConstExpr())) {
    var_define = std::string(size.expr.Str().get());
    std::string tiling_var = this->tiling_data.Str() + "." + var_define;
    ge::Expression tiling_sizevar = ge::Symbol(tiling_var.c_str());
    this->sizes.emplace_back(std::make_pair(size.expr, tiling_sizevar));
  }
}

void codegen::Tiler::AddAxis(const ascir::Axis &axis) {
  auto [new_axis, insert_success] = this->axis.emplace(axis.id, codegen::Axis(axis));
  if (!insert_success) {
    ERROR_PRINT("Codegen insert axis[%ld] fail", axis.id);
    throw std::invalid_argument("Duplicate axis id " + to_string(axis.id));
  }
}

const bool IsOuter(ascir::Axis &axis) {
  return (axis.type == ascir::Axis::Type::kAxisTypeBlockOuter || axis.type == ascir::Axis::Type::kAxisTypeTileOuter);
}

const bool IsInner(ascir::Axis &axis) {
  return (axis.type == ascir::Axis::Type::kAxisTypeBlockInner || axis.type == ascir::Axis::Type::kAxisTypeTileInner);
}

const bool Tiler::IsFrom(ascir::AxisId src, ascir::AxisId dst) const {
  if (src == dst) {
    return true;
  }

  auto axis = this->GetAxis(src);
  for (auto from : axis.from) {
    if (from == dst || IsFrom(from, dst)) {
      return true;
    }
  }

  return false;
}

std::string codegen::Tiler::Size(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  std::string str_ret;
  if (using_int_tiling_data) {
    // 默认tiling_data是uint32_t的，而ascendc不支持将uint32_t转为float
    // 因此参与float计算时，需要特殊调整为int
    str_ret = "((int)" + std::string((size.Replace(this->sizes)).Str().get()) + ")";
  } else {
    str_ret = std::string((size.Replace(this->sizes)).Str().get());
  }
  return str_ret;
}

std::string codegen::Tiler::ActualSize(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  std::string str_ret;
  if (using_int_tiling_data) {
    // 默认tiling_data是uint32_t的，而ascendc不支持将uint32_t转为float
    // 因此参与float计算时，需要特殊调整为int
    auto replace_actual = size.Replace(this->actual_sizes);
    str_ret = "((int)" + std::string((replace_actual.Replace(this->sizes)).Str().get()) + ")";
  } else {
    // 优先替换为actual size,再替换tiling成员中设置的size
    auto replace_actual = size.Replace(this->actual_sizes);
    str_ret = std::string((replace_actual.Replace(this->sizes)).Str().get());
  }
  return str_ret;
}

std::string Tiler::TensorActualSize(const Tensor &tensor) const {
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }

  stringstream ss;

  for (int i = 0; i < tensor.vectorized_axis.size(); i++) {
    if (i != 0) {
      ss << " + ";
    }

    auto &axis = this->GetAxis(tensor.vectorized_axis[i]);
    auto &stride = tensor.vectorized_strides[i];

    ss << "(" + axis.actual_size.Str() + " - 1)";
    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
  }

  ss << " + 1";
  return ss.str();
}

std::string Tiler::TensorVectorizedSize(const Tensor &tensor) const {
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }
  stringstream ss;

  for (int i = 0; i < tensor.vectorized_axis.size(); i++) {
    if (i != 0) {
      ss << " + ";
    }

    auto &axis = this->GetAxis(tensor.vectorized_axis[i]);
    auto &stride = tensor.vectorized_strides[i];

    ss << "(" + this->Size(axis.size) + " - 1)";
    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
  }

  ss << " + 1";
  return ss.str();
}

const Axis &Tiler::GetAxis(const ascir::AxisId id) const {
  auto iter = this->axis.find(id);
  if (iter == this->axis.end()) {
    ERROR_PRINT("Codegen axis[%ld] not found", id);
    throw std::runtime_error("Axis not found " + to_string(id));
  }

  return iter->second;
}

Axis &Tiler::_GetAxis(const ascir::AxisId id) {
  auto iter = this->axis.find(id);
  if (iter == this->axis.end()) {
    ERROR_PRINT("Codegen axis[%ld] not found", id);
    throw std::runtime_error("Axis not found " + to_string(id));
  }

  return iter->second;
}

std::string codegen::Tiler::AxisSize(const ascir::AxisId id) const {
  return this->Size(this->GetAxis(id).size);
}

std::string codegen::Tiler::AxisSize(const Axis &axis) const {
  return this->Size(axis.size);
}

std::string codegen::Tiler::LoopSizeCal() const {
  std::stringstream ss;
  ascir::AxisId outer_axis_id = ge::kIdNone;
  ascir::AxisId inner_axis_id = ge::kIdNone;

  for (auto& [out_id, out_axis] : this->axis) {
    if (out_axis.type != ascir::Axis::Type::kAxisTypeBlockOuter) { continue; }
    outer_axis_id = out_id;

    inner_axis_id = ge::kIdNone;
    for (auto& [in_id, in_axis] : this->axis) {
      if (in_axis.type == ascir::Axis::Type::kAxisTypeBlockInner && in_axis.from == out_axis.from) {
        inner_axis_id = in_id;
        break;
      }
    }

    if (inner_axis_id == ge::kIdNone) {
      ERROR_PRINT("Codegen out axis[%s] has no relative block inner axis", out_axis.Str().c_str());
      throw std::runtime_error("out axis " + out_axis.Str() + "has no relative block inner axis");
    }
    std::string from = this->AxisSize(GetAxis(GetAxis(outer_axis_id).from[0]));
    std::string outter_axis = GetAxis(outer_axis_id).Str();
    std::string origin_axis_size = this->AxisSize(GetAxis(GetAxis(outer_axis_id).from[0]));
    std::string inner_axis_size = this->AxisSize(GetAxis(inner_axis_id));
    std::string loop_size = "(" + outter_axis + " + 1 ) * " + inner_axis_size + " > " + origin_axis_size
                            + " ? " + origin_axis_size + " - " + outter_axis + " * " + inner_axis_size
                            + " : " + inner_axis_size;
    ss << GetAxis(inner_axis_id).loop_size.DefineConst(move(loop_size)) << std::endl;
    // 这里的break是因为假设只有一个Block_outter轴，支持多个后就可以去掉
    break;
  }
  return ss.str();
}

std::string codegen::Tiler::GenAxisSizeNew(const ascir::AxisId id) const {
  stringstream ss;

  auto axis = this->GetAxis(id);
  if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
      ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
      ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
      ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  } else if (IsOuter(axis)) {
      auto from = this->GetAxis(axis.from[0]);
      auto inner = this->GetAxis(axis.split_pair_other_id);
      ss << "const " << axis.axis_size.AsArg() << " = " << from.loop_size.Str() << " / " << inner.axis_size.Str() << ";" << endl;
      ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << " + (" << inner.tail_size << " > 0);" << endl;
  } else if (IsInner(axis)) {
      auto from = this->GetAxis(axis.from[0]);
      ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
      ss << "const " << axis.tail_size.AsArg() << " = " << from.loop_size << " % " << axis.axis_size << ";" << endl;
  } else if (axis.type == ascir::Axis::Type::kAxisTypeMerged) {
      ss << "const " << axis.axis_size.AsArg() << " = ";
      for (auto f: axis.from) {
        ss << this->GetAxis(f).loop_size.Str() << " * ";
      }
      ss << "1;" << endl;

      ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
      ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  }

  return ss.str();
}

std::string codegen::Tiler::GenInnerLoopSizeAndActualSize(const ascir::AxisId id) const {
  stringstream ss;

  auto axis = this->GetAxis(id);
  if (!IsInner(axis)) {
    return "";
  }

  auto outter = this->GetAxis(axis.split_pair_other_id);
  ss << "const " << axis.actual_size.AsArg() << " = " <<
      outter.Str() << " < " << outter.axis_size <<
      " ? " << axis.axis_size.Str() <<
      " : " << axis.tail_size.Str() << ";" << endl;
  ss << "const " << axis.loop_size.AsArg() << " = " << axis.actual_size.Str() << ";" << endl;
  ge::Expression actual_size = ge::Symbol(axis.actual_size.name.c_str());
  this->actual_sizes.emplace_back(std::make_pair(axis.size_expr, actual_size));
  return ss.str();
}

std::string codegen::Tiler::CalcFromAxis(const ascir::AxisId id) const {
  stringstream ss;
  auto axis = this->GetAxis(id);
  if (IsInner(axis)) {
    auto from = this->GetAxis(axis.from[0]);
    auto peer = this->GetAxis(axis.split_pair_other_id);
    ss << "const " << from.AsArg() << " = "
        << peer.Str() << " * " << this->Size(axis.size)
        << " + " << axis.Str() << ";" << std::endl;
    ss << this->CalcFromAxis(from.id);
  } else if (axis.type == Axis::Type::kAxisTypeMerged) {
    for (int i = 0; i < axis.from.size(); i++) {
      auto& from = this->GetAxis(axis.from[i]);
      ss << "const " << from.AsArg() << " = " << axis.Str();
      ss << " / ";
      ss << "(";
        for (int j = i + 1; j < axis.from.size(); j++) {
          ss << this->GetAxis(axis.from[j]).loop_size << " * ";
        }
      ss << "1)";
      ss << " % " << this->GetAxis(axis.from[i]).loop_size << ";" << std::endl;
    }
    for (auto from: axis.from) {
      ss << this->CalcFromAxis(from);
    }
  }

  return ss.str();
}

std::string codegen::Tiler::BlockOutterAxisDefine() {
  stringstream code;

  code << this->block_dim.Define("GetBlockIdx()") << std::endl;

  for (auto& [id, axis] : this->axis) {
    if (axis.type != ascir::Axis::Type::kAxisTypeBlockOuter) {
      continue;
    }

    stringstream axis_value;
    axis_value << this->block_dim.name << " % " << axis.loop_size;
    code << axis.Define(axis_value.str(), true);
    code << " ";

    code << this->block_dim.name << " /= " << axis.loop_size << ";";
    code << std::endl;
  }

  return code.str();
}

std::string KernelUtils::Max() {
  return "KernelUtils::Max";
}

std::string KernelUtils::Sum() {
  return "KernelUtils::Sum";
}

std::string KernelUtils::BlkNum(ge::DataType dtype) {
  std::stringstream ss;
  ss << "KernelUtils::BlkNum<" << Tensor::DtypeName(dtype) << ">";
  return ss.str();
}

std::string KernelUtils::BlkAlign(ge::DataType dtype) {
  return "KernelUtils::BlkAlign<" + Tensor::DtypeName(dtype) + ">";
}

std::string KernelUtils::SizeAlign() {
  return "KernelUtils::SizeAlign";
}

TPipe::TPipe(const std::string &name, const Tiler &tiler)
    : Variable(Type{"TPipe"}, name), tiler(tiler), tmp_buf(Type{"LocalTensor<uint8_t>"}, "tmp_buf") {}


Tensor& TPipe::AddTensor(const Tensor& tensor) {
  auto [ret, is_insert] = this->tensors.emplace(tensor.id, tensor);
  if (!is_insert) {
    ERROR_PRINT("Codegen tensor[%ld,%s] is already added", tensor.id, tensor.name.c_str());
    throw std::invalid_argument("Tensor is already added " + to_string(tensor.id) + " " + tensor.name);
  }

  auto &t = ret->second;
  if (t.merge_scope != ge::kIdNone &&
          (t.alloc_type == ge::AllocType::kAllocTypeQueue || t.alloc_type == ge::AllocType::kAllocTypeBuffer)) {
    auto merge_scope = this->merge_scopes.find(t.merge_scope);
    if (merge_scope == this->merge_scopes.end()) {
      auto [new_scope, is_insert] = this->merge_scopes.emplace(t.merge_scope, MergeScope{t.merge_scope, t.position});
      new_scope->second.tensors.push_back(t.id);
    } else {
      if (merge_scope->second.position != t.position) {
        ERROR_PRINT("Merge scope for tensor[%s] position mismatch between %d and %d", t.name.c_str(),
                    static_cast<int32_t>(t.position), static_cast<int32_t>(merge_scope->second.position));
        throw std::runtime_error("Merge scope position mismatch between " + to_string(static_cast<int32_t>(t.position)) + " and " +
                                 to_string(static_cast<int32_t>(merge_scope->second.position)));
      }
      merge_scope->second.tensors.push_back(t.id);
    }
  }

  if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
    if (t.que_id == ge::kIdNone) {
        ERROR_PRINT("Codegen tensor[%ld,%s] queue is none", t.id, t.name.c_str());
        throw std::runtime_error("Tensor queue is none " + to_string(t.id) + " " + t.name + ", tensor_size:" + t.size.Str());
    }

    TQue* que = nullptr;
    auto iter = this->ques.find(t.que_id);
    if (iter == this->ques.end()) {
        auto [new_que, is_insert] = this->ques.emplace(t.que_id, TQue{t.que_id, t.position});
        que = &new_que->second;
    } else {
        que = &iter->second;
    }

    if (t.merge_scope != ge::kIdNone) {
        que->merge_scopes.insert(t.merge_scope);
    } else {
        que->not_merge_tensors.insert(t.id);
    }
  } else if (t.alloc_type == ge::AllocType::kAllocTypeBuffer) {
    if (t.buf_id == ge::kIdNone) {
        ERROR_PRINT("Codegen tensor[%ld,%s] buffer is none", t.id, t.name.c_str());
        throw std::runtime_error("Tensor buffer is None " + to_string(t.id) + " " + t.name);
    }

    TBuf *buf = nullptr;
    auto iter = this->bufs.find(t.buf_id);
    if (iter == this->bufs.end()) {
        auto [new_buf, is_insert] = this->bufs.emplace(t.buf_id, TBuf{t.buf_id, t.position});
        buf = &new_buf->second;
    } else {
        buf = &iter->second;
    }

    if (buf->position != t.position) {
        ERROR_PRINT("Codegen buf position mismatch for tensor[%s] between %d and %d", t.name.c_str(),
                    static_cast<int32_t>(t.position), static_cast<int32_t>(buf->position));
        throw std::runtime_error("Buf position mismatch for " + t.name + " between " + to_string(static_cast<int32_t>(t.position)) + " and " +
                                 to_string(static_cast<int32_t>(buf->position)));
    }

    if (t.merge_scope != ge::kIdNone) {
        buf->merge_scopes.insert(t.merge_scope);
    } else {
        buf->not_merge_tensors.insert(t.id);
    }
  }

  return t;
}

Tensor& TPipe::AddTensor(const ascir::TensorAttr &tensor, const std::string& name) {
  auto tensor_val_name = codegen::GenValueName(name);
  return this->AddTensor(Tensor(tensor, tensor_val_name));
}

Tensor& TPipe::AddTensor(const ascir::TensorAttr &tensor, const float const_value, const std::string& name) {
  auto tensor_val_name = codegen::GenValueName(name);
  return this->AddTensor(Tensor(tensor, const_value, tensor_val_name));
}

Tensor& TPipe::AddTensor(const ascir::TensorAttr &tensor, const ascir::SizeExpr& const_value, const std::string& name) {
  auto tensor_val_name = codegen::GenValueName(name);
  return this->AddTensor(Tensor(tensor, const_value, tensor_val_name));
}

const TQue &TPipe::GetQue(const ascir::QueId id) const {
  auto iter = this->ques.find(id);
  if (iter == this->ques.end()) {
    ERROR_PRINT("Codegen que[%d] not found", id);
    throw std::runtime_error("Que not found " + to_string(id));
  }

  return iter->second;
}

const TBuf &TPipe::GetBuf(const ascir::BufId id) const {
  auto iter = this->bufs.find(id);
  if (iter == this->bufs.end()) {
    ERROR_PRINT("Codegen buf[%d] not found", id);
    throw std::runtime_error("Buf not found " + to_string(id));
  }

  return iter->second;
}

const Tensor &TPipe::GetTensor(const ascir::TensorId id) const {
  auto iter = this->tensors.find(id);
  if (iter == this->tensors.end()) {
    ERROR_PRINT("Codegen tensor[%ld] not found", id);
    throw std::runtime_error("Tensor not found " + to_string(id));
  }

  return iter->second;
}

std::string TPipe::TensorAlloc(const Tensor& tensor) const {
  if (tensor.is_constant) {
    return "";
  }

  std::stringstream ss;
  ss << tensor.Define() << std::endl;

  const Variable* buf;
  if (tensor.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      buf = &GetBuf(tensor.buf_id).buf;
  } else if (tensor.alloc_type == ge::AllocType::kAllocTypeQueue) {
      buf = &GetQue(tensor.que_id).buf;
  } else if (tensor.alloc_type == ge::AllocType::kAllocTypeGlobal) {
      buf = &tensor;
  } else {
      ERROR_PRINT("Codegen tensor[%ld, %s] alloc type[%d] not supported", tensor.id, tensor.name.c_str(),
                  static_cast<int32_t>(tensor.alloc_type));
      throw std::runtime_error("Tensor alloc type not supported " + to_string(static_cast<int32_t>(tensor.alloc_type)));
  }

  if (tensor.merge_scope == ge::kIdNone) {
      ss << tensor << ".SetAddrWithOffset(" << *buf << ", 0);" << std::endl;
  } else {
      ERROR_PRINT("Codegen tensor[%ld, %s] merge scope[%ld] not supported", tensor.id, tensor.name.c_str(),
                  tensor.merge_scope);
      throw std::runtime_error("Tensor merge scope not supported " + to_string(static_cast<int32_t>(tensor.merge_scope)));
  }

  return ss.str();
}

std::string TPipe::InitTQueBuffers(const TQue &que) const {
  stringstream ss;
  ss << this->name << "."
     << "InitBuffer(" << que << ", " << que.buf_num << ", " << KernelUtils::BlkAlign() << "(" << que.size << "));";
  return ss.str();
}

std::string TPipe::InitTBufBuffer(const TBuf &buf) const {
  stringstream ss;
  ss << this->name << "."
     << "InitBuffer(" << buf << ", " << KernelUtils::BlkAlign() << "(" << buf.size << "));";
  return ss.str();
}

std::string TPipe::TensorSizeCalc() const {
  stringstream ss;

  for (auto& [id, t] : this->tensors) {
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      ss << t.size.DefineConst(this->tiler.TensorVectorizedSize(t)) << std::endl;
      ss << t.que_buf_num.DefineConst(to_string(t.que_buf_num_value)) << std::endl;
    } else if (t.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      ss << t.size.DefineConst(this->tiler.TensorVectorizedSize(t)) << std::endl;
    }
  }

  return ss.str();
}

std::string TPipe::TensorActualSizeCalc(const ascir::TensorId id) const {
  stringstream ss;

  auto &t = GetTensor(id);
  ss << t.actual_size.DefineConst(this->tiler.TensorActualSize(t));
  ss << std::endl;

  return ss.str();
}


std::string TPipe::MergeScopeSizeCalc() const {
  stringstream ss;

  for (auto &[id, merge_scope] : this->merge_scopes) {
    stringstream tensor_size_sum;
    stringstream tensor_depth_max;
    stringstream tensor_bufnum_max;

    tensor_size_sum << KernelUtils::Sum() << "(";
    tensor_depth_max << KernelUtils::Max() << "(";
    tensor_bufnum_max << KernelUtils::Max() << "(";

    bool first = true;
    for (auto tid : merge_scope.tensors) {
      auto tensor = this->tensors.find(tid);
      if (tensor == this->tensors.end()) {
        ERROR_PRINT("Codegen tensor[%ld] not found", tid);
        throw std::runtime_error("Tensor not found: " + std::to_string(tid));
      }

      if (tensor->second.alloc_type != ge::AllocType::kAllocTypeQueue &&
          tensor->second.alloc_type != ge::AllocType::kAllocTypeBuffer) {
        ERROR_PRINT("Codegen tensor[%ld] is not alloc from que/buf", tid);
        throw std::runtime_error("Tensor " + tensor->second.name + " is not alloc from que/buf");
      }

      if (first) {
        first = false;
      } else {
        tensor_size_sum << ", ";
        if (tensor->second.alloc_type == ge::AllocType::kAllocTypeQueue) {
          tensor_depth_max << ", ";
          tensor_bufnum_max << ", ";
        }
      }

      tensor_size_sum << tensor->second.size << " * " << "sizeof(" << Tensor::DtypeName(tensor->second.dtype) << ")";
      if (tensor->second.alloc_type == ge::AllocType::kAllocTypeQueue) {
        tensor_depth_max << tensor->second.que_depth;
        tensor_bufnum_max << tensor->second.que_buf_num;
      }
    }

    tensor_size_sum << ")";
    tensor_depth_max << ")";
    tensor_bufnum_max << ")";

    ss << merge_scope.size.DefineConst(tensor_size_sum.str()) << std::endl;
    ss << merge_scope.buf_num.DefineConst(tensor_bufnum_max.str()) << std::endl;
  }

  return ss.str();
}

std::string TPipe::LocalTQueAlloc() const {
  stringstream ss;

  for (auto& [id, que] : this->ques) {
    stringstream tensor_size_max;
    stringstream tensor_depth_max;
    stringstream tensor_bufnum_max;

    tensor_size_max << KernelUtils::Max() << "(";
    tensor_depth_max << KernelUtils::Max() << "(";
    tensor_bufnum_max << KernelUtils::Max() << "(";

    bool is_first = true;

    for (auto mid : que.merge_scopes) {
      auto merge_scope = this->merge_scopes.find(mid);
      if (merge_scope == this->merge_scopes.end()) {
        ERROR_PRINT("Codegen merge scope not found:%ld", mid);
        throw std::runtime_error("Merge scope not found: " + std::to_string(mid));
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
        tensor_depth_max << ", ";
        tensor_bufnum_max << ", ";
      }

      tensor_size_max << merge_scope->second.size;
      tensor_depth_max << merge_scope->second.depth;
      tensor_bufnum_max << merge_scope->second.buf_num;
    }

    for (auto tid : que.not_merge_tensors) {
      auto tensor = this->tensors.find(tid);
      if (tensor == this->tensors.end()) {
        ERROR_PRINT("Codegen tensor not found:%ld", tid);
        throw std::runtime_error("Tensor not found: " + std::to_string(tid));
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
        tensor_depth_max << ", ";
        tensor_bufnum_max << ", ";
      }

      tensor_size_max << tensor->second.size << " * sizeof(" << Tensor::DtypeName(tensor->second.dtype) << ")";
      tensor_depth_max << tensor->second.que_depth;
      tensor_bufnum_max << tensor->second.que_buf_num;
    }

    tensor_size_max << ")";
    tensor_depth_max <<")";
    tensor_bufnum_max << ")";

    ss << que.size.DefineConst(tensor_size_max.str()) << std::endl;
    ss << que.buf_num.DefineConst(tensor_bufnum_max.str()) << std::endl;
    ss << que.Define() << std::endl;
    ss << this->InitTQueBuffers(que) << std::endl;
    ss << std::endl;
  }

  return ss.str();
}

std::string TPipe::TmpBufAlloc() const {
  std::stringstream ss;
  ss << "TBuf<TPosition::VECCALC> tmp_tbuf;" << std::endl;
  ss << "tpipe.InitBuffer(tmp_tbuf, 8 * 1024);" <<std::endl;
  ss << this->tmp_buf.AsArg() << " = tmp_tbuf.Get<uint8_t>();" << std::endl;
  return ss.str();
}

std::string TPipe::LocalTBufAlloc() const {
  stringstream ss;

  for (auto &[id, buf] : this->bufs) {
    stringstream tensor_size_max;
    tensor_size_max << KernelUtils::Max() << "(";

    bool is_first = true;
    for (auto mid : buf.merge_scopes) {
      auto merge_scope = this->merge_scopes.find(mid);
      if (merge_scope == this->merge_scopes.end()) {
        ERROR_PRINT("Codegen merge scope not found:%ld", mid);
        throw std::runtime_error("Merge scope not found: " + std::to_string(mid));
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
      }

      tensor_size_max << merge_scope->second.size;
    }

    for (auto tid : buf.not_merge_tensors) {
      auto tensor = this->tensors.find(tid);
      if (tensor == this->tensors.end()) {
        ERROR_PRINT("Codegen tensor not found:%ld", tid);
        throw std::runtime_error("Tensor not found: " + std::to_string(tid));
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
      }

      tensor_size_max << tensor->second.size << " * sizeof(" << Tensor::DtypeName(tensor->second.dtype) << ")";
    }

    tensor_size_max << ")";

    ss << buf.size.DefineConst(tensor_size_max.str()) << std::endl;
    ss << buf.Define() << std::endl;
    ss << this->InitTBufBuffer(buf) << std::endl;
    ss << buf.AllocBuf() << std::endl;
    ss << std::endl;
  }

  return ss.str();
}

std::string TPipe::LocalTensorQueBufAlloc() const {
  stringstream ss;

  ss << this->TensorSizeCalc();
  ss << std::endl;
  ss << this->MergeScopeSizeCalc();
  ss << std::endl;
  ss << this->LocalTBufAlloc();
  ss << this->LocalTQueAlloc();

  return ss.str();
}

std::string TPipe::SyncMte3ToMte2(const Tensor in_tensor) const {
  stringstream ss;
  std::string event_name = in_tensor.Str() + "_e";
  std::string sync_name = in_tensor.Str() + "_s";

  ss << "auto " << event_name << " = tpipe.AllocEventID<HardEvent::MTE3_MTE2>();" << std::endl
      << "TQueSync<PIPE_MTE3, PIPE_MTE2> " << sync_name << ";" << std::endl
      << sync_name << ".SetFlag(" << event_name << ");" << std::endl
      << sync_name << ".WaitFlag(" << event_name << ");" << std::endl
      << "tpipe.ReleaseEventID<HardEvent::MTE3_MTE2>(" << event_name << ");" << std::endl;
  return ss.str();
}

int LoopAxisDistance(const std::vector<ascir::AxisId> &current_loop,
                     const std::vector<ascir::AxisId> &node_sched_axis,
                     const ascir::AxisId node_loop_axis) {
  if (node_sched_axis.size() == 0 || node_loop_axis == ge::kIdNone) {
    return current_loop.size();
  }

  int same_axis_num = 0;
  for (int i = 0; i < node_sched_axis.size() && i < current_loop.size(); ++i) {
    if (node_sched_axis[i] == current_loop[i]) {
      same_axis_num++;
    } else if (node_sched_axis[i] == node_loop_axis) {
      break;
    }
  }

  int loop_axis_pos = -1;
  for (int i = 0; i < node_sched_axis.size(); ++i) {
    if (node_loop_axis == node_sched_axis[i]) {
      loop_axis_pos = i;
      break;
    }
  }

  if (loop_axis_pos < 0) {
    ERROR_PRINT("Codegen node loop axis not found in node_sched_axis");
    throw std::runtime_error("Node loop axis not found in node_sched_axis.");
  }

  if (same_axis_num < current_loop.size()) {
    if (loop_axis_pos < same_axis_num) {
      return - (current_loop.size() - loop_axis_pos);
    } else {
      return - (current_loop.size() - same_axis_num);
    }
  } else {
    return (loop_axis_pos + 1) - current_loop.size();
  }
}

ApiTensor::ApiTensor()
    : id(ge::kIdNone),
      reuse_from(nullptr),
      reuse_next(nullptr),
      write(nullptr)
{}

ApiCall::ApiCall(const ascir::NodeView& node) {
  this->unit = node->attr.api.unit;
  this->type = node->GetType();

  if (!IsOps<Output>(node)) {
    for(auto o : node->outputs()) {
      auto& t = this->outputs.emplace_back();
      t.id = o->attr.mem.tensor_id;
      t.write = this;
    }
  }
}

std::string NopApicall(std::string func, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                       const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                       const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    return "";
}

std::string CastApicall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  ss << "Cast" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
     << "RoundMode::CAST_NONE, " << x.actual_size << ");" << std::endl;
  return ss.str();
}

std::string UnaryApicall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    auto x = inputs[0].get();
    auto y = outputs[0].get();
    stringstream ss;
    ss << unaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << x.actual_size << ");" << std::endl;
    return ss.str();
}

std::string NoImplApicall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  stringstream ss;
  return ss.str();
}

std::string UnaryApiTmpCall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    auto x = inputs[0].get();
    auto y = outputs[0].get();
    stringstream ss;
    ss << unaryname << "("
       << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
       << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
       << x.actual_size << ","
       << tpipe.tmp_buf
       << ");" << std::endl;
    return ss.str();
}

std::string UnaryApiTmpV2Call(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    auto x = inputs[0].get();
    auto y = outputs[0].get();
    stringstream ss;
    ss << unaryname << "("
       << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
       << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
       << tpipe.tmp_buf << ","
       << x.actual_size
       << ");" << std::endl;
    return ss.str();
}

std::string NegApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                          const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  ss << "Muls(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
    << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
    << "(" << Tensor::DtypeName(x.dtype) << ")(-1), "
    << x.actual_size << ");" << std::endl;
  return ss.str();
}

std::string BinaryApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                          const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    size_t x1_idx = 0;
    size_t x2_idx = 1;
    bool switch_scalar = false;
    if (inputs[0].get().is_constant) {
      x1_idx = 1;
      x2_idx = 0;
      switch_scalar = true;
    }
    auto x1 = inputs[x1_idx].get();
    auto x2 = inputs[x2_idx].get();

    bool isScalar = (x2.is_constant);
    auto y = outputs[0].get();
    stringstream ss;
    if (isScalar) {
      if (binaryname == "Div" && switch_scalar) {
        ss << "ScalarDiv(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
          << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
          << "(" << Tensor::DtypeName(x1.dtype) << ")" << x2 << ", "
          << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
      } else if (binaryname == "Div") {
        ss << "Muls(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
          << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
          << "(" << Tensor::DtypeName(x1.dtype) << ")" << x2 << "_recip" << ", "
          << x1.actual_size << ");" << std::endl;
      } else {
        ss << binaryname << "s(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
          << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
          << "(" << Tensor::DtypeName(x1.dtype) << ")" << x2 << ", "
          << x1.actual_size << ");" << std::endl;
      }
    } else {
      ss << binaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
        << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
        << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
        << x1.actual_size << ");" << std::endl;
    }
    return ss.str();
}

std::string WhereApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  size_t x1_idx = 0;
  size_t x2_idx = 1;
  size_t x3_idx = 2;
  auto x1 = inputs[x1_idx].get();
  auto x2 = inputs[x2_idx].get();
  auto x3 = inputs[x3_idx].get();
  auto y = outputs[0].get();

  // todo 暂不支持非标量且需要广播的场景
  stringstream ss;
  ss << binaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "  // 输出
     << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], ";                    // 输入1
  if (x2.is_constant) {
    ss << "(" << Tensor::DtypeName(x2.dtype) << ")" << x2 << ", ";  // 输入2
  } else {
    ss << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], ";  // 输入2
  }
  if (x3.is_constant) {
    ss << "(" << Tensor::DtypeName(x3.dtype) << ")" << x3 << ", ";  // 输入3
  } else {
    ss << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "], ";  // 输入3
  }
  ss << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
  return ss.str();
}

std::string BinaryTmpApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                             const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  size_t x1_idx = 0;
  size_t x2_idx = 1;

  auto x1 = inputs[x1_idx].get();
  auto x2 = inputs[x2_idx].get();

  auto y = outputs[0].get();
  stringstream ss;
  ss << binaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
     << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
     << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
     << x1.actual_size << ","
     << tpipe.tmp_buf
     <<");"<< std::endl;
  return ss.str();
}

std::string CompareApicall(std::string compare_mode, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    auto x1 = inputs[0].get();
    auto x2 = inputs[1].get();
    auto y = outputs[0].get();
    stringstream ss;
    if (x2.is_constant) {
      ss << "CompareScalarExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << ", "
         << "CMPMODE::" << compare_mode << ", "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else {
      ss << "CompareExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
         << "CMPMODE::" << compare_mode << ", "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    }
    
    return ss.str();
}

std::string ReduceApicall(std::string api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                          const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    std::map<std::string, pair<std::string, std::string>> api_names = {
        {"Max", {"WholeReduceMaxAdapt", "Max"}},
        {"Min", {"WholeReduceMinAdapt", "Min"}},
        {"Sum", {"WholeReduceSumAdapt", "Add"}},
        {"Mean", {"WholeReduceMeanAdapt", "Add"}},
    };
    auto iter = api_names.find(api_name);
    if (iter == api_names.end()) {
        ERROR_PRINT("Codegen unsupported reduce api::%s", api_name.c_str());
        throw std::runtime_error("Unsupported reduce api: " + api_name);
    }

    auto& [reduce_func, binary_func] = iter->second;

    auto x = inputs[0].get();
    auto y = outputs[0].get();

    auto m_pos = x.vectorized_axis_pos[0];
    auto k_pos = x.vectorized_axis_pos[1];

    stringstream ss;
    std::cout<<"Tensor::DtypeName(y.dtype ) == "<<Tensor::DtypeName(y.dtype)<<std::endl;
    ss << "ReduceLast<"
            << Tensor::DtypeName(y.dtype) << ", "
            << reduce_func << ", "
            << binary_func
        << ">" << "("
        << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
        << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
        << tpipe.tiler.Size(x.axis_size[m_pos]) << ", "
        << tpipe.tiler.Size(x.axis_size[k_pos]) << ", "
        << KernelUtils::SizeAlign() << "(" << tpipe.tiler.Size(x.axis_size[k_pos])
        << ", 32 / sizeof(" << Tensor::DtypeName(y.dtype) << "))" << ", "
        << tpipe.tmp_buf
        << ");" << std::endl;
    return ss.str();
}

std::string ReduceProdApicall(std::string api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
    auto x = inputs[0].get();
    auto y = outputs[0].get();

    auto m_pos = x.vectorized_axis_pos[0];
    auto k_pos = x.vectorized_axis_pos[1];

    stringstream ss;
    std::cout<<"Tensor::DtypeName(y.dtype ) == "<<Tensor::DtypeName(y.dtype)<<std::endl;
    ss << "uint32_t tmp_reduce_shape[] = {"
    << tpipe.tiler.Size(x.axis_size[m_pos]) << ", "
    << tpipe.tiler.Size(x.axis_size[k_pos]) << "};"
    << std::endl;
    ss << "ReduceProdExtend<"
    << Tensor::DtypeName(y.dtype) << ", true>" << "("
    << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
    << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
    << tpipe.tmp_buf << ", "
    << "tmp_reduce_shape, "
    << "true"
    << ");" << std::endl;
    return ss.str();
}

/* schedule默认按照向量化轴对齐，对于split、concat这种需要按照concat_dim/split_dim来对齐的，codegen的load/store根据axis_strides
   和vectorized_strides找到对齐的轴 */
void MergeVecAxisContinous(const Tensor& tensor, uint32_t &vec_cur_index, ge::Expression cur_gm_stride,
                           std::vector<std::pair<ge::Expression, ge::Expression>> &ub_info,
                           std::vector<std::pair<ge::Expression, ge::Expression>> &gm_info) {
  if (tensor.axis.size() < tensor.vectorized_axis.size()) {
    ERROR_PRINT("vectorized_axis is not match with tensor axis");
    return;
  }
  for (uint32_t i = 0; i < tensor.axis.size(); i++) {
    if (tensor.vectorized_axis[vec_cur_index] != tensor.axis[i]) {
      continue;
    }
    if (tensor.axis_strides[i] == 0) {
      vec_cur_index++;
      continue;
    }
    if (ub_info.empty() && gm_info.empty()) {
      ub_info.push_back({tensor.axis_size[i], tensor.vectorized_strides[vec_cur_index]});
      gm_info.push_back({tensor.axis_size[i], tensor.axis_strides[i]});
      cur_gm_stride = tensor.axis_strides[i];
      vec_cur_index++;
    } else {
      if (cur_gm_stride == tensor.axis_size[i] * tensor.axis_strides[i]) {
        cur_gm_stride = tensor.axis_strides[i];
        vec_cur_index++;
      } else {
        cur_gm_stride = tensor.axis_strides[i];
        ub_info.push_back({tensor.axis_size[i], tensor.vectorized_strides[vec_cur_index]});
        gm_info.push_back({tensor.axis_size[i], tensor.axis_strides[i]});
        vec_cur_index++;
      }
    }
  }

  // 轴连续时按照axis_strides和vectorized_strides调整padding轴
  if (gm_info.size() == 1) {
    int32_t padding_axis = -1;
    // 从后往前找第一个axis_strides和vectorized_strides不相等的轴
    for (uint32_t i = tensor.vectorized_axis.size() - 1; i > 0; i--) {
      if (tensor.vectorized_strides[i] != tensor.axis_strides[tensor.axis_strides.size() - tensor.vectorized_strides.size() + i]) {
        padding_axis = i;
        break;
      }
    }

    //找到了padding轴，把padding轴及前边的轴的shape合并
    if (padding_axis != -1) {
      ub_info[0].first = One;
      for (uint32_t i = 0; i <= padding_axis; i++) {
        ub_info[0].first = ub_info[0].first * tensor.axis_size[tensor.axis.size() - tensor.vectorized_axis.size() + i];
      }
      gm_info[0].first = ub_info[0].first;
      ub_info[0].second = tensor.vectorized_strides[padding_axis];
      gm_info[0].second = tensor.axis_strides[tensor.axis.size() - tensor.vectorized_axis.size() + padding_axis];
    }
  }
}

std::tuple<std::vector<std::pair<ge::Expression, ge::Expression>>,
           std::vector<std::pair<ge::Expression, ge::Expression>>>
MakeMteDataCopyStride(const Tensor &tensor) {
  std::vector<std::pair<ge::Expression, ge::Expression>> ub_info;
  std::vector<std::pair<ge::Expression, ge::Expression>> gm_info;
  ge::Expression cur_gm_stride;
  uint32_t vec_index = 0U;
  MergeVecAxisContinous(tensor, vec_index, cur_gm_stride, ub_info, gm_info);
  return std::make_tuple(gm_info, ub_info);
}

std::string LoadApiCall(const std::string &api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  std::stringstream ss;
  auto gm = inputs[0].get();
  auto ub = outputs[0].get();

  auto [gm_info, ub_info] = MakeMteDataCopyStride(ub);
  if (gm_info.size() == 0) {
    ss << "DataCopyExtend("
       << ub << "[0], "
       << gm << "[0], "
       << "1);" << std::endl;
  } else if (gm_info.size() == 1) {
    ss << "DataCopyExtend("
       << ub << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, ub) << "], "
       << gm << "[" << tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides) << "], "
       << tpipe.tiler.ActualSize(ub_info[0].first) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].second) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].first) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].second)
       << ");" << std::endl;
  } else if (gm_info.size() == 2) {
    // 非对齐 并且 跳轴场景在执行阶段判断是否支持
    ss << "if (" << tpipe.tiler.ActualSize(gm_info[1].second) << " != "
       << tpipe.tiler.ActualSize(ub_info[1].second) << ") {"
       << "  ASSERT(false && \"not align and skip axis, load not support.\");  }" << std::endl;

    ss << "DataCopyExtend("
       << ub << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, ub) << "], "
       << gm << "[" << tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides) << "], "
       << tpipe.tiler.ActualSize(ub_info[0].first) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].second) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].first) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].second)
       << ");" << std::endl;
  } else {
    throw std::runtime_error("Not support load api call" + api_name);
  }
  return ss.str();
}

std::string StoreApiCall(const std::string &api_name, const TPipe &tpipe,
                         const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  std::stringstream ss;
  auto gm = outputs[0].get();
  auto ub = inputs[0].get();

  auto [gm_info, ub_info] = MakeMteDataCopyStride(ub);
  if (gm_info.size() == 0) {
    ss << "DataCopyExtend("
       << gm << "[0], "
       << ub << "[0], "
       << "1);" << std::endl;
  } else if (gm_info.size() == 1) {
    ss << "DataCopyExtend("
       << gm << "[" << tpipe.tiler.Offset(current_axis, gm.axis, gm.axis_strides) << "], "
       << ub << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, ub) << "], "
       << tpipe.tiler.ActualSize(gm_info[0].first) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].second) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].first) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].second)
       << ");" << std::endl;
  } else if (gm_info.size() == 2) {
    // 非对齐 并且 跳轴场景在执行阶段判断是否支持
    ss << "if (" << tpipe.tiler.ActualSize(gm_info[1].second) << " != "
       << tpipe.tiler.ActualSize(ub_info[1].second) << ") {"
       << "  ASSERT(false && \"not align and skip axis, store not support.\");  }" << std::endl;

    ss << "DataCopyExtend("
       << gm << "[" << tpipe.tiler.Offset(current_axis, gm.axis, gm.axis_strides) << "], "
       << ub << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, ub) << "], "
       << tpipe.tiler.ActualSize(gm_info[0].first) << ", "
       << tpipe.tiler.ActualSize(gm_info[0].second) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].first) << ", "
       << tpipe.tiler.ActualSize(ub_info[0].second)
       << ");" << std::endl;
  } else {
    throw std::runtime_error("Not support store api call" + api_name);
  }
  return ss.str();
}

std::string BroadcastOneAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const Tensor &in, const Tensor &out, const vector<int> &brd_axis_idx) {
  std::stringstream ss;
  auto dtype_size = ge::GetSizeByDataType(out.dtype);
  if (dtype_size <= 0) {
    ERROR_PRINT("BroadcastOneAxis error output dtype[%d]", static_cast<int32_t>(out.dtype));
    throw std::runtime_error("Error output dtype");
  }
  ge::Expression src0(Zero), src1(Zero), src2(Zero);
  ge::Expression dst0(Zero), dst1(Zero), dst2(Zero);
  if (in.vectorized_axis.size() == 2) {
    src0 = in.axis_size[in.vectorized_axis_pos[0]];
    src1 = in.axis_size[in.vectorized_axis_pos[1]];

    dst0 = out.axis_size[out.vectorized_axis_pos[0]];
    dst1 = ge::sym::Align(out.axis_size[out.vectorized_axis_pos[1]], 32 / dtype_size);
    if (brd_axis_idx[0] == 0) {
      // 首轴广播要求尾轴32B对齐
      src1 = ge::sym::Align(in.axis_size[in.vectorized_axis_pos[1]], 32 / dtype_size);
    }
  } else {
    if (brd_axis_idx[0] == 0) {
      // 广播轴是第一个向量化轴，后续非广播轴相同直接合并，相当于(1,B) ->(A,B)
      src0 = in.axis_size[in.vectorized_axis_pos[0]];
      dst0 = out.axis_size[out.vectorized_axis_pos[0]];
      for (int i = 1; i < in.vectorized_axis.size(); i++) {
        if (in.vectorized_strides[i] == 0 && out.vectorized_strides[i] == 0) {  // in out均为补轴直接跳过
          LOG_PRINT("Waring in/out vec axis[%d] stride both zero", i);
          continue;
        }
        if (src1 == 0 && dst1 == 0) {
          src1 = One;
          dst1 = One;
        }
        if (i == in.vectorized_axis.size() - 1) {
          // 要求尾轴对齐
          src1 = src1 * ge::sym::Align(in.axis_size[in.vectorized_axis_pos[i]], 32 / dtype_size);
          dst1 = dst1 * ge::sym::Align(out.axis_size[out.vectorized_axis_pos[i]], 32 / dtype_size);
        } else  {
          src1 = src1 * in.axis_size[in.vectorized_axis_pos[i]];
          dst1 = dst1 * out.axis_size[out.vectorized_axis_pos[i]];
        }
      }
    } else {
      for (int i = 0; i < brd_axis_idx[0]; i++) {
        if (in.vectorized_strides[i] == 0 && out.vectorized_strides[i] == 0) {
          LOG_PRINT("Waring in/out vec axis[%d] stride both zero", i);
          continue;
        }
        if (src0 == 0 && dst0 == 0) {
          src0 = One;
          dst0 = One;
        }
        src0 = src0 * in.axis_size[in.vectorized_axis_pos[i]];
        dst0 = dst0 * out.axis_size[out.vectorized_axis_pos[i]];
      }
      src1 = in.axis_size[in.vectorized_axis_pos[brd_axis_idx[0]]];
      dst1 = out.axis_size[out.vectorized_axis_pos[brd_axis_idx[0]]];
      if (brd_axis_idx[0] + 1 < in.vectorized_axis.size()) {
        // 广播轴不是最后一个向量化轴
        for (int i = brd_axis_idx[0] + 1; i < in.vectorized_axis.size(); i++) {
          if (in.vectorized_strides[i] == 0 && out.vectorized_strides[i] == 0) {
            LOG_PRINT("Waring in/out vec axis[%d] stride both zero", i);
            continue;
          }
          if (src2 == 0 && dst2 == 0) {
            src2 = One;
            dst2 = One;
          }
          if (i == in.vectorized_axis.size() - 1) {
            // 要求尾轴对齐
            src2 = src2 * ge::sym::Align(in.axis_size[in.vectorized_axis_pos[i]], 32 / dtype_size);
            dst2 = dst2 * ge::sym::Align(out.axis_size[out.vectorized_axis_pos[i]], 32 / dtype_size);
          } else  {
            src2 = src2 * in.axis_size[in.vectorized_axis_pos[i]];
            dst2 = dst2 * out.axis_size[out.vectorized_axis_pos[i]];
          }
        }
      }
    }
  }
  ss << "Broadcast("
      << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], "
      << in << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, in) << "], "
      << tpipe.tiler.ActualSize(src0) << ", "
      << tpipe.tiler.ActualSize(src1) << ", "
      << tpipe.tiler.ActualSize(src2) << ", "
      << tpipe.tiler.ActualSize(dst0) << ", "
      << tpipe.tiler.ActualSize(dst1) << ", "
      << tpipe.tiler.ActualSize(dst2) << ", "
      << tpipe.tmp_buf
      << ");" << std::endl;
  return ss.str();
}

std::string BroadcastTwoAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const Tensor &in, const Tensor &out, const vector<int> &brd_axis_idx) {
  std::stringstream ss;
  auto dtype_size = ge::GetSizeByDataType(out.dtype);
  if (dtype_size <= 0) {
    ERROR_PRINT("BroadcastOneAxis error output dtype[%d]", static_cast<int32_t>(out.dtype));
    throw std::runtime_error("Error output dtype");
  }
  ge::Expression src0(Zero), src1(Zero), src2(Zero);
  ge::Expression dst0(Zero), dst1(Zero), dst2(Zero);
  if (brd_axis_idx[0] + 1 == brd_axis_idx[1]) {
    if (brd_axis_idx[0] == 0) {
      // 广播轴是前两个向量化轴，后续非广播轴相同直接合并，相当于(1,1,C) ->(A,B,C)
      src0 = in.axis_size[in.vectorized_axis_pos[0]];
      dst0 = out.axis_size[out.vectorized_axis_pos[0]];
      src1 = in.axis_size[in.vectorized_axis_pos[1]];
      dst1 = out.axis_size[out.vectorized_axis_pos[1]];
      for (int i = 2; i < in.vectorized_axis.size(); i++) {
        if (in.vectorized_strides[i] == 0 && out.vectorized_strides[i] == 0) {  // in out均为补轴直接跳过
          LOG_PRINT("Waring in/out vec axis[%d] stride both zero", i);
          continue;
        }
        if (src2 == 0 && dst2 == 0) {
          src2 = One;
          dst2 = One;
        }
        if (i == in.vectorized_axis.size() - 1) {
          // 要求尾轴对齐
          src2 = src2 * ge::sym::Align(in.axis_size[in.vectorized_axis_pos[i]], 32 / dtype_size);
          dst2 = dst2 * ge::sym::Align(out.axis_size[out.vectorized_axis_pos[i]], 32 / dtype_size);
        } else  {
          src2 = src2 * in.axis_size[in.vectorized_axis_pos[i]];
          dst2 = dst2 * out.axis_size[out.vectorized_axis_pos[i]];
        }
      }
    } else if (brd_axis_idx[1] + 1 == in.vectorized_axis.size()) {
      // 广播轴是后两个向量化轴，后续非广播轴相同直接合并，相当于(A,1,1) ->(A,B,C)
      src1 = in.axis_size[in.vectorized_axis_pos[brd_axis_idx[0]]];
      dst1 = out.axis_size[out.vectorized_axis_pos[brd_axis_idx[0]]];
      src2 = in.axis_size[in.vectorized_axis_pos[brd_axis_idx[1]]];
      dst2 = out.axis_size[out.vectorized_axis_pos[brd_axis_idx[1]]];
      for (int i = 0; i < brd_axis_idx[0]; i++) {
        if (in.vectorized_strides[i] == 0 && out.vectorized_strides[i] == 0) {  // in out均为补轴直接跳过
          LOG_PRINT("Waring in/out vec axis[%d] stride both zero", i);
          continue;
        }
        if (src0 == 0 && dst0 == 0) {
          src0 = One;
          dst0 = One;
        }
        if (i == in.vectorized_axis.size() - 1) {
          // 要求尾轴对齐
          src0 = src0 * ge::sym::Align(in.axis_size[in.vectorized_axis_pos[i]], 32 / dtype_size);
          dst0 = dst0 * ge::sym::Align(out.axis_size[out.vectorized_axis_pos[i]], 32 / dtype_size);
        } else  {
          src0 = src0 * in.axis_size[in.vectorized_axis_pos[i]];
          dst0 = dst0 * out.axis_size[out.vectorized_axis_pos[i]];
        }
      }
    } else {
      ERROR_PRINT("Codegen broadcast not support two broadcast axis in middle");
      throw std::runtime_error("Codegen broadcast not support two broadcast axis.");
    }
  } else {
    ERROR_PRINT("Codegen broadcast not support two broadcast axis");
    throw std::runtime_error("Codegen broadcast not support two broadcast axis.");
  }
  ss << "Broadcast("
      << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], "
      << in << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, in) << "], "
      << tpipe.tiler.ActualSize(src0) << ", "
      << tpipe.tiler.ActualSize(src1) << ", "
      << tpipe.tiler.ActualSize(src2) << ", "
      << tpipe.tiler.ActualSize(dst0) << ", "
      << tpipe.tiler.ActualSize(dst1) << ", "
      << tpipe.tiler.ActualSize(dst2) << ", "
      << tpipe.tmp_buf
      << ");" << std::endl;
  return ss.str();
}

std::string BroadcastScalar(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const Tensor &in, const Tensor &out) {
  std::stringstream ss;
  std::string int64_tmp_buf;
  if (in.dtype == ge::DT_INT64) {
    int64_tmp_buf = ", " + tpipe.tmp_buf.name;
  }
  if (in.is_constant) {
    ss << "Duplicate(" << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], " << in.name << ", "
       << out.actual_size << int64_tmp_buf << ");" << std::endl;
  } else {
    ss << "Duplicate(" << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], " << in << ".GetValue(0), "
       << out.actual_size << int64_tmp_buf << ");" << std::endl;
  }
  return ss.str();
}

std::string BroadcastApiCall(const std::string& api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                             const std::vector<std::reference_wrapper<const Tensor>> &outputs)
{
    auto x = inputs[0].get();
    auto y = outputs[0].get();
    // constant-broadcast scene.
    bool tensor_constant = true;
    for (int i = 0; i < x.vectorized_axis.size(); i++) {
      auto& src_repeat = x.axis_size[x.vectorized_axis_pos[i]];
      if (src_repeat != 1) {
        tensor_constant = false;
        break;
      }
    }
    if (x.is_constant || tensor_constant) {
      return BroadcastScalar(tpipe, current_axis, x, y);
    }

    if (x.vectorized_axis.size() != y.vectorized_axis.size()) {
      ERROR_PRINT("Codegen broadcast input vec axis size[%zu] not equal output vec axis size[%zu]",
                  x.vectorized_axis.size(), y.vectorized_axis.size());
      throw std::runtime_error("Broadcast input output vectorized axis error.");
    }

    vector<int> brd_axis;
    for (int i = 0; i < x.vectorized_axis.size(); i++) {
      auto& dst_repeat = y.axis_size[y.vectorized_axis_pos[i]];
      auto& src_repeat = x.axis_size[x.vectorized_axis_pos[i]];
      if (dst_repeat == src_repeat) {
        continue;
      }
      brd_axis.push_back(i);
    }
    std::stringstream ss;
    if (brd_axis.size() == 0) {
      // DataCopy 32B align
      ss << "DataCopy("
         << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << KernelUtils::SizeAlign() << "(" << y.actual_size << ", 32 / sizeof(" << Tensor::DtypeName(y.dtype) << "))"
         << ");" << std::endl;
      return ss.str();
    }

    if (brd_axis.size() == 1) {
      ss << BroadcastOneAxis(tpipe, current_axis, x, y, brd_axis);
    } else if (brd_axis.size() == 2) {
      ss << BroadcastTwoAxis(tpipe, current_axis, x, y, brd_axis);
    }
    return ss.str();
}

std::string ConcatApicall(std::string api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                          const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    ERROR_PRINT("Codegen input or output tensor is empty");
    throw std::runtime_error("Concat input or output tensor is empty.");
  }

  // 生成concat dim
  stringstream ss;
  auto x0 = inputs[0].get();
  auto y = outputs[0].get();
  if (x0.vectorized_axis.size() != y.vectorized_axis.size()) {
    ERROR_PRINT("Codegen concat input output vectorized axis not equal");
    throw std::runtime_error("Concat input output vectorized axis not equal.");
  }

  uint32_t ori_concat_dim{0U};
  for (uint32_t i = 0U; i < x0.axis_size.size(); ++i) {
    if (x0.axis_size[i] != y.axis_size[i]) {
      ori_concat_dim = i;
      break;
    }
  }
  for (int i = 0; i < y.vectorized_axis.size(); i++) {
    auto pos = y.vectorized_axis_pos[i];
    if (pos == ori_concat_dim) {
      ss << "uint32_t concat_dim = " << i <<";" << std::endl;
    }
  }

  // 生成concat输出参数
  // template<typename T, int dim_size>
  // struct ConcatParams {
  //   uint32_t shape[dim_size];
  //   uint32_t stride[dim_size];
  //   LocalTensor<T>& tensor;
  // };

  ge::Expression y_first_shape_expr = One;
  ge::Expression y_first_stride_expr = One;
  ge::Expression y_last_shape_expr = One;
  ge::Expression y_last_stride_expr = One;
  auto& tiler = tpipe.tiler;

  ss << "const ConcatParams<" + Tensor::DtypeName(y.dtype) + ", " << y.vectorized_axis.size() << ">"
     << " dst_params = {" << std::endl << ".shape  = {";
  for (int i = 0; i < y.vectorized_axis.size(); i++) {
    auto pos = y.vectorized_axis_pos[i];
    ss  << tiler.Size(y.axis_size[pos]);
    if (i != y.vectorized_axis.size() - 1) {
      ss << ", ";
    }
  }
  ss << "}," << std::endl << ".stride = {";
  for (int i = 0; i < y.vectorized_axis.size(); i++) {
    auto pos = y.vectorized_axis_pos[i];
    ss  << tiler.Size(y.vectorized_strides[i]);
    if (i != y.vectorized_axis.size() - 1) {
      ss << ", ";
    }
  }

  ss << "}," << std::endl << ".tensor = " << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "]," << std::endl
     << "};" << std::endl;

  // 生成concat输入参数
  ss << "const ConcatParams<" + Tensor::DtypeName(y.dtype) + ", " <<  y.vectorized_axis.size() << "> srcs_params["
     << std::to_string(inputs.size())
     << "] = {"
     << std::endl;

  for (auto &input : inputs) {
    auto x = input.get();
    ss << "{" << std::endl << ".shape  = {";
    for (int i = 0; i < x.vectorized_axis.size(); i++) {
      auto pos = x.vectorized_axis_pos[i];
      ss << tiler.Size(x.axis_size[pos]);
      if (i != x.vectorized_axis.size()) {
        ss << ", ";
      }
    }
    ss << "}," << std::endl << ".stride = {";
    for (int i = 0; i < x.vectorized_axis.size(); i++) {
      ss << tiler.Size(x.vectorized_strides[i]);
      if (i != x.vectorized_axis.size() - 1) {
        ss << ", ";
      }
    }
    ss << "}," << std::endl << ".tensor = " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "]," << std::endl
       << "}," << std::endl;
  }
  ss << "};" << std::endl;

  // 调用api
  ss << "ConcatExtend<"
     << Tensor::DtypeName(y.dtype)
     << ", " << y.vectorized_axis.size() << ", "
     << std::to_string(inputs.size())
     << ">(dst_params, srcs_params, concat_dim, "
     << tpipe.tmp_buf
     << ");" << std::endl;

  return ss.str();
}

std::string ZerosLikeApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                          const std::vector<std::reference_wrapper<const Tensor>> &outputs) {
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  std::string int64_tmp_buf = "";
  if (y.dtype == ge::DT_INT64) {
    int64_tmp_buf = ", " + tpipe.tmp_buf.name;
  }
  ss << "Duplicate(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], ("
     << Tensor::DtypeName(y.dtype) << ")0, " << x.actual_size << int64_tmp_buf << ");" << std::endl;
  return ss.str();
}

std::string ApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis) const {
  using Funcptr = std::function<std::string(std::string, const TPipe&, const std::vector<ascir::AxisId>&,
                                            const std::vector<std::reference_wrapper<const Tensor>>&,
                                            const std::vector<std::reference_wrapper<const Tensor>>&)>;
  map<std::string, pair<std::string, Funcptr>> type2apicall = {
      {Load::Type, {"Load", LoadApiCall}},
      {Store::Type, {"Store", StoreApiCall}},
      {Broadcast::Type, {"Broadcast", BroadcastApiCall}},

      {Nop::Type, {"Nop", NopApicall}},
      {Cast::Type, {"Cast", CastApicall}},
      {Abs::Type, {"Abs", UnaryApicall}},
      {Exp::Type, {"Exp", UnaryApicall}},
      {Sqrt::Type, {"Sqrt", UnaryApicall}},
      {Rsqrt::Type, {"RsqrtExtend", UnaryApiTmpCall}},
      {Neg::Type, {"Neg", NegApicall}},
      {Relu::Type, {"Relu", UnaryApicall}},
      {Reciprocal::Type, {"Reciprocal", UnaryApicall}},
      {Erf::Type, {"Erf", UnaryApicall}},
      {Sign::Type, {"SignExtend", UnaryApiTmpCall}},
      {Tanh::Type, {"Tanh", UnaryApiTmpV2Call}},
      {Isnan::Type, {"IsnanExtend", UnaryApiTmpCall}},
      {Div::Type, {"Div", BinaryApicall}},
      {Sub::Type, {"Sub", BinaryApicall}},
      {Add::Type, {"Add", BinaryApicall}},
      {Mul::Type, {"Mul", BinaryApicall}},
      {TrueDiv::Type, {"Div", BinaryApicall}},
      {Minimum::Type, {"Min", BinaryApicall}},
      {Maximum::Type, {"Max", BinaryApicall}},
      {LogicalOr::Type, {"LogicalOr", BinaryTmpApicall}},
      {LogicalAnd::Type, {"LogicalAnd", BinaryTmpApicall}},
      {LogicalNot::Type, {"LogicalNot", UnaryApiTmpCall}},

      {Max::Type, {"Max", ReduceApicall}},
      {Sum::Type, {"Sum", ReduceApicall}},
      {Min::Type, {"Min", ReduceApicall}},
      {Mean::Type, {"Mean", ReduceApicall}},
      {Prod::Type, {"Prod", ReduceProdApicall}},

      {Where::Type, {"Where", WhereApicall}},
      {Select::Type, {"Where", WhereApicall}},

      {Ge::Type, {"GE", CompareApicall}},
      {Eq::Type, {"EQ", CompareApicall}},
      {Ne::Type, {"NE", CompareApicall}},
      {Gt::Type, {"GT", CompareApicall}},
      {Le::Type, {"LE", CompareApicall}},
      {Concat::Type, {"Concat", ConcatApicall}},
      {Sigmoid::Type, {"SigmoidExtend", UnaryApiTmpCall}},
      {ZerosLike::Type, {"ZerosLike", ZerosLikeApicall}}
  };

  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (auto in: this->inputs) {
    input_tensors.emplace_back(tpipe.GetTensor(in->id));
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (auto out: this->outputs) {
    output_tensors.emplace_back(tpipe.GetTensor(out.id));
  }

  stringstream ss;
  auto it = type2apicall.find(this->type);
  if (it == type2apicall.end()) {
      ERROR_PRINT("Codegen unsupported API call:%s", type.c_str());
      throw std::runtime_error("Unsupported API call: " + this->type);
  }

  auto &[api_name, func] = it->second;
  ss << func(api_name, tpipe, current_axis, input_tensors, output_tensors);
  return ss.str();
}

bool IsFirstRead(const ApiCall& call, const ApiTensor& tensor) {
  return !tensor.reads.empty() && tensor.reads[0] == &call;
}

bool IsUnitFirstRead(const ApiCall& call, const ApiTensor& tensor) {
  for (auto r: tensor.reads) {
    if (r->unit != call.unit) {
      continue;
    }

    if (r == &call) {
      return true;
    } else {
      return false;
    }
  }

  return false;
}

bool IsLastRead(const ApiCall& call, const ApiTensor& tensor) {
  return !tensor.reads.empty() && tensor.reads.back() == &call;
}

bool IsInplaceOutput(const ApiCall& call, const ApiTensor& tensor) {
  for (auto in: call.inputs) {
    if (in->reuse_next == &tensor) {
      return true;
    }
  }
  return false;
}

void ApiCall::WaitInputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<int64_t> handled_tensors;
  for (auto in : this->inputs) {
    auto it = std::find(handled_tensors.begin(), handled_tensors.end(), in->id);
    if (it != handled_tensors.end()) {
      LOG_PRINT("WaitInputs tensor id[%ld] from same tensor", in->id);
      continue;
    }
    handled_tensors.push_back(in->id);
    auto t = tpipe.GetTensor(in->id);
    if (this->unit == ge::ComputeUnit::kUnitVector) {
      if (t.position == ge::Position::kPositionVecIn && IsFirstRead(*this, *in)) {
        ss << tpipe.GetQue(t.que_id).DequeBuf(false);
      } else if (t.position == ge::Position::kPositionVecCalc && IsFirstRead(*this, *in)) {
        ss << "pipe_barrier(PIPE_V);" << std::endl;
      } else if (t.position == ge::Position::kPositionVecOut && IsUnitFirstRead(*this, *in)) {
        ss << "pipe_barrier(PIPE_V);" << std::endl;
      }
    } else if (this->unit == ge::ComputeUnit::kUnitMTE2) {
      if ((t.position == ge::Position::kPositionVecOut || t.position == ge::Position::kPositionVecIn) &&
          IsUnitFirstRead(*this, *in)) {
        ss << tpipe.GetQue(t.que_id).DequeBuf(false);
      } else if (t.position == ge::Position::kPositionGM && IsUnitFirstRead(*this, *in) && in->write->type == Store::Type) {
        ss << tpipe.SyncMte3ToMte2(t) << std::endl;
      }
    }
  }
}

void ApiCall::AllocOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto &out : this->outputs) {
    auto t = tpipe.GetTensor(out.id);
    if (t.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      if (out.reuse_from != nullptr) {
        ss << "pipe_barrier(PIPE_V);" << std::endl;
      }

      ss << tpipe.TensorActualSizeCalc(t.id);
      ss << tpipe.TensorAlloc(t);
    }

    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (this->unit == ge::ComputeUnit::kUnitMTE2 && t.position == ge::Position::kPositionVecIn) {
        if (out.reuse_from != nullptr) {
          ss << tpipe.GetQue(t.que_id).AllocBuf(false);
        } else {
          ss << tpipe.GetQue(t.que_id).AllocBuf();
        }
      } else if (this->unit == ge::ComputeUnit::kUnitVector && t.position == ge::Position::kPositionVecOut) {
        if (!IsInplaceOutput(*this, out)) {
          if (out.reuse_from == nullptr) {
            ss << tpipe.GetQue(t.que_id).AllocBuf();
          } else if (out.reuse_from->write->unit == ge::ComputeUnit::kUnitVector) {
            if (tpipe.GetTensor(out.reuse_from->id).position == ge::Position::kPositionVecOut) {
              ss << tpipe.GetQue(t.que_id).AllocBuf(false);
            } else {
              ss << "pipe_barrier(PIPE_V);" << std::endl;
            }
          } else if (out.reuse_from->write->unit == ge::ComputeUnit::kUnitMTE2) {
            ss << tpipe.GetQue(t.que_id).AllocBuf(false);
          }
        }
      } else if (this->unit == ge::ComputeUnit::kUnitVector && t.position == ge::Position::kPositionVecCalc) {
        if (out.reuse_from == nullptr) {
          // vec ..> store
          // vec ..> vec ..> store
          ss << tpipe.GetQue(t.que_id).AllocBuf();
        } else if (tpipe.GetTensor(out.reuse_from->id).position == ge::Position::kPositionVecOut) {
          // vec -> store -> free ..> alloc -> vec
          ss << tpipe.GetQue(t.que_id).AllocBuf(false);
        } else {
          // load ..> vec
          // vec ..> vec
          ss << "pipe_barrier(PIPE_V);" << std::endl;
        }
      } else {
        std::runtime_error("Unsupported case.");
      }

      ss << tpipe.TensorActualSizeCalc(t.id);
      ss << tpipe.TensorAlloc(t);
    }
  }
}

void ApiCall::SyncOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto out: this->outputs) {
    auto t = tpipe.GetTensor(out.id);
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (t.position == ge::Position::kPositionVecIn || t.position == ge::Position::kPositionVecOut) {
        ss << tpipe.GetQue(t.que_id).EnqueBuf();
      }
    }
  }
}

void ApiCall::FreeInputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto in: this->inputs) {
    if (!IsLastRead(*this, *in)) {
      continue;
    }

    auto t = tpipe.GetTensor(in->id);
    auto reuse_next = in->reuse_next == nullptr ? nullptr : &tpipe.GetTensor(in->reuse_next->id);
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (reuse_next == nullptr) {
        // 1 alloc -> load ..> vec ..> vec ..> vec -> free
        // 2 alloc -> vec ..> vec ..> store -> free
        // 3 alloc -> vec ..> store -> free -> alloc ..> vec -> free
        ss << tpipe.GetQue(t.que_id).FreeBuf();
      } else if (t.position == ge::Position::kPositionVecOut) {
        // vec ..> store -> free -> alloc -> vec
        ss << tpipe.GetQue(t.que_id).FreeBuf();
      } else if (reuse_next != nullptr && reuse_next->position == ge::Position::kPositionVecIn) {
        // alloc -> load -> vec -> free ..> alloc -> load
        ss << tpipe.GetQue(t.que_id).FreeBuf();
      }
    }
  }
}

void ApiCall::FreeUnusedOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto out: this->outputs) {
    if (out.reads.size() != 0) {
      continue;
    }

    auto t = tpipe.GetTensor(out.id);
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (out.reuse_next == nullptr) {
        ss << tpipe.GetQue(t.que_id).FreeBuf();
      } else if (t.position == ge::Position::kPositionVecOut) {
        ss << tpipe.GetQue(t.que_id).FreeBuf();
      }
    }
  }
}

Loop::Loop(const ascir::AxisId axis) : axis(axis) {
}

void Loop::AddLoop(Loop *loop) {
  LoopBody tmp;
  tmp.type = LoopBody::LOOP;
  tmp.loop = loop;
  this->body.emplace_back(tmp);
  loop->parent = this;
}

void Loop::AddCall(ApiCall *call) {
  LoopBody tmp;
  tmp.type = LoopBody::CALL;
  tmp.call = call;
  this->body.emplace_back(tmp);
}


void Loop::ConstructFromNodes(ascir::NodeViewVisitorConst nodes) {
  auto current_loop = this;
  std::vector<ascir::AxisId> current_axis;

  std::map<ascir::TensorId, ApiCall*> tensor_calls;
  map<ascir::BufId, ApiTensor*> buf_last_use;
  map<ascir::QueId, ApiTensor*> que_last_use;

  for (auto node: nodes) {
    // Loop enter or create
    //std::cout<<"node:"<<node->GetNamePtr()<<", ComputeUnit:"<<node->attr.api.unit<<std::endl;
    printf("node:%s, ComputeUnit:%u\r\n", node->GetNamePtr(), node->attr.api.unit);
    if (node->attr.api.unit != ge::ComputeUnit::kUnitNone) {
      auto node_axis = node->attr.sched.axis;
      auto node_loop_axis = node->attr.sched.loop_axis;
      auto loop_distance = LoopAxisDistance(current_axis, node_axis, node_loop_axis);
      while (loop_distance != 0) {
        if (loop_distance > 0) {
          auto axis = node_axis[current_axis.size()];
          current_axis.push_back(axis);
          current_loop->AddLoop(new Loop(axis));
          current_loop = current_loop->body.back().loop;
        } else {
          current_axis.pop_back();
          current_loop = current_loop->parent;
        }

        loop_distance = LoopAxisDistance(current_axis, node_axis, node_loop_axis);
      }
    }

    // Add call
    auto call = new ApiCall(node);
    current_loop->AddCall(call);

    for (auto in : node->inputs()) {
      if (in == nullptr) {
        call->inputs.emplace_back(nullptr);
        continue;
      }

      auto in_call = tensor_calls.find(in->attr.mem.tensor_id);
      if (in_call == tensor_calls.end()) {
        ERROR_PRINT("Codegen node[%s] no API call found for input tensor id[%ld]", node->GetNamePtr(), in->attr.mem.tensor_id);
        throw std::runtime_error("No API call found for input tensor");
      }

      auto in_index = ge::ascir::AscTensorUtils::Index(*in);
      auto in_tensor = &in_call->second->outputs[in_index];
      in_tensor->reads.push_back(call);
      call->inputs.emplace_back(in_tensor);
      LOG_PRINT("node[%s] input tensor id[%ld] from call type[%s] outputs[%d], read by call type[%s]",
                node->GetNamePtr(), in->attr.mem.tensor_id, in_call->second->type.c_str(), in_index, call->type.c_str());
    }

    if (IsOps<Output>(node)) {
      continue;
    }
    for (auto out : node->outputs()) {
      tensor_calls.insert({out->attr.mem.tensor_id, call});

      auto out_index = ge::ascir::AscTensorUtils::Index(*out);
      if (out->attr.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
        LOG_PRINT("Que[%ld] update last use call type[%s] output[%d]", out->attr.que.id, call->type.c_str(),  out_index);
        auto reused_tensor = que_last_use.find(out->attr.que.id);
        if (reused_tensor != que_last_use.end()) {
          reused_tensor->second->reuse_next = &call->outputs[out_index];
          call->outputs[out_index].reuse_from = reused_tensor->second;
          LOG_PRINT("Que[%ld] tensor id[%ld] reuse from tensor id[%ld]", out->attr.que.id,
                    call->outputs[out_index].id, reused_tensor->second->id);
        }
        que_last_use[out->attr.que.id] = &call->outputs[out_index];
      } else if (out->attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
        LOG_PRINT("Buf[%ld] update last use call type[%s] output[%d]", out->attr.buf.id, call->type.c_str(), out_index);
        auto reused_tensor = buf_last_use.find(out->attr.buf.id);
        if (reused_tensor != buf_last_use.end()) {
          reused_tensor->second->reuse_next = &call->outputs[out_index];
          call->outputs[out_index].reuse_from = reused_tensor->second;
          LOG_PRINT("Buf[%ld] tensor id[%ld] reuse from tensor id[%ld]", out->attr.buf.id,
                    call->outputs[out_index].id, reused_tensor->second->id);
        }
        buf_last_use[out->attr.buf.id] = &call->outputs[out_index];
      }
    }
  }
}

void Loop::Destruct() {
  for (auto body: this->body) {
    if (body.type == LoopBody::LOOP) {
      body.loop->Destruct();
      delete body.loop;
    } else if (body.type == LoopBody::CALL) {
      delete body.call;
    }
  }
}

void Loop::GenerateBody(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                     std::stringstream &ss) const {
  std::set<ascir::AxisId> vectorized_axis;
  for (auto body: this->body) {
    if (body.type != LoopBody::CALL || body.call->unit == ge::ComputeUnit::kUnitNone) {
      continue;
    }

    for (auto o: body.call->outputs) {
      auto tensor = tpipe.GetTensor(o.id);
      for (auto axis: tensor.vectorized_axis) {
        if (vectorized_axis.find(axis) == vectorized_axis.end()) {
          ss << tpipe.tiler.GenInnerLoopSizeAndActualSize(axis);
        }
        vectorized_axis.insert(axis);
      }
    }
  }

  for (auto body : this->body) {
    if (body.type == LoopBody::LOOP) {
      body.loop->GenerateLoop(tiler, tpipe, current_axis, ss);
    } else {
      if (body.call->unit == ge::ComputeUnit::kUnitNone) {
        continue;
      }
      body.call->WaitInputs(tpipe, ss);
      body.call->AllocOutputs(tpipe, ss);

      ss << body.call->Generate(tpipe, current_axis);

      body.call->SyncOutputs(tpipe, ss);
      body.call->FreeInputs(tpipe, ss);
      body.call->FreeUnusedOutputs(tpipe, ss);
      ss << std::endl;
    }
  }
}

void Loop::GenerateLoop(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                     std::stringstream &ss) const {
  if (this->axis == ge::kIdNone) {
   this->GenerateBody(tiler, tpipe, current_axis, ss);
   return;
  }

  auto axis = tiler.GetAxis(this->axis);
  current_axis.push_back(this->axis);

  if (axis.type == Axis::Type::kAxisTypeBlockOuter) {
    ss << tiler.GenInnerLoopSizeAndActualSize(axis.split_pair_other_id);
    this->GenerateBody(tiler, tpipe, current_axis, ss);
  } else {
    ss << "for (" << axis.AsArg() << " = 0; " << axis << " < " << axis.loop_size.Str() << "; " << axis << "++) "
       << "{" << std::endl;
    ss << tiler.CalcFromAxis(axis.id);
    this->GenerateBody(tiler, tpipe, current_axis, ss);
    ss << "}" << std::endl;
  }

  current_axis.pop_back();
}

std::string Loop::Generate(const Tiler& tiler, const TPipe& tpipe) const {
  std::vector<ascir::AxisId> current_axis;
  stringstream ss;
  this->GenerateLoop(tiler, tpipe, current_axis, ss);
  return ss.str();
}

Kernel::Kernel(const std::string& name)
    : name(name),
      tiler(name + "TilingData", "t"),
      workspace_arg("workspace"),
      tpipe("tpipe", this->tiler),
      root_loop(ge::kIdNone) {}

Kernel::~Kernel() {
  root_loop.Destruct();
}

std::string Kernel::TilingKeyFuncDeclare(const std::string &impl_graph_name) const {
    const char* flags[] = {"inline", "__aicore__"};
    const char* return_type = "void";

    std::stringstream ss;
    for (auto flag : flags) {
      ss << flag << " ";
    }
    ss << return_type << " ";
    ss << CamelToLowerSneak(impl_graph_name) << "(";
    for (auto& input : this->inputs) {
      ss << input.AsArg() << ", ";
    }
    for (auto& output : this->outputs) {
      ss << output.AsArg() << ", ";
    }
    ss << this->workspace_arg.AsArg() << ", ";
    ss << this->tiler.tiling_data.AsArg();
    ss << ")";
    return ss.str();
}

std::string Kernel::GlobalTensorInit() const {
  std::stringstream ss;
  for (int i = 0; i < this->inputs.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->input_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      ERROR_PRINT("Codegen input tensor id[%ld] not found", this->input_tensors[i]);
      throw std::runtime_error("Input tensor not found: " + std::to_string(this->input_tensors[i]));
    }

    ss << tensor->second.Define() << std::endl;
    ss << tensor->second.SetGlobalBuffer(this->inputs[i]) << std::endl;
  }

  for (int i = 0; i < this->outputs.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->output_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      ERROR_PRINT("Codegen output tensor id[%ld] not found", this->output_tensors[i]);
      throw std::runtime_error("Output tensor not found: " + std::to_string(this->output_tensors[i]));
    }

    ss << tensor->second.Define() << std::endl;
    ss << tensor->second.SetGlobalBuffer(this->outputs[i]) << std::endl;
  }

  for (int i = 0; i < this->constant_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->constant_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      ERROR_PRINT("Codegen concat tensor id[%ld] not found", this->constant_tensors[i]);
      throw std::runtime_error("Constant tensor not found: " + std::to_string(this->constant_tensors[i]));
    }

    std::cout<<"const_value_expr:"<<tensor->second.const_value_expr.Str().get()<<std::endl;

    string const_value = tensor->second.const_value_expr == 0
        ? to_string(tensor->second.const_value)
        : tiler.Size(tensor->second.const_value_expr, true);
    ss << tensor->second.DefineConst(const_value.c_str()) << std::endl;

    std::cout<<"ss:"<<std::endl<<ss.str()<<std::endl;

    ss << tensor->second.DefineConstReciprocal() << std::endl;
    std::cout<<"ss:"<<std::endl<<ss.str()<<std::endl;
  }

  std::stringstream offset_ss;
  offset_ss << "0";
  for (size_t i = 0UL; i < this->workspaces.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->workspace_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      ERROR_PRINT("Codegen workspace tensor id[%ld] not found", this->workspace_tensors[i]);
      throw std::runtime_error("Workspace tensor not found: " + std::to_string(this->workspace_tensors[i]));
    }

    ss << tensor->second.Define() << std::endl;
    ss << tensor->second.SetGlobalBuffer(this->workspaces[i], offset_ss.str()) << std::endl;
    offset_ss << " + " << KernelUtils::BlkAlign() << "(" << this->tiler.Size(tensor->second.GetTensorSize()) << ")";
  }
  return ss.str();
}

std::string Kernel::LocalTensorQueBufAlloc() const {
  stringstream ss;

  ss << this->tpipe.Define() << std::endl;
  ss << std::endl;

  ss << this->tpipe.TmpBufAlloc() << std::endl;
  ss << std::endl;

  ss << this->tpipe.LocalTensorQueBufAlloc();

  ss << std::endl;

  return ss.str();
}

bool IsWorkspaceTensor(ascir::TensorView &output) {
  for (auto &peer_input : output.anchor.GetPeerInDataAnchors()) {
    auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
    if (IsOps<Workspace>(next_node)) {
      return true;
    }
  }

  return false;
}

Kernel Kernel::ParseGraph(const ascir::ImplGraph &graph) {
  Kernel kernel(graph.GetName());

  // Parse kernel input output
  for (auto input : graph.GetInputNodes()) {
    if (!IsOps<Data>(input)) {
      ERROR_PRINT("Codegen unsupported input[%s] type[%s]", input->GetName().c_str(), input->GetType().c_str());
      throw std::runtime_error("Unsupported input type: " + input->GetName() + " " + input->GetType());
    }
    kernel.inputs.emplace_back(GM_ADDR(input->GetName()));
    kernel.input_tensors.emplace_back(input->outputs[0].attr.mem.tensor_id);
  }

  for (auto output : graph.GetAllNodes()) {
    if (IsOps<Output>(output)) {
      kernel.outputs.emplace_back(GM_ADDR(output->GetName()));
      kernel.output_tensors.emplace_back(output->inputs[0].attr.mem.tensor_id);
    }
  }

  for (auto node: graph.GetAllNodes()) {
    if (IsOps<Constant>(node) || IsOps<IndexExpr>(node)) {
      kernel.constant_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
    }
    if (IsOps<Workspace>(node)) {
      kernel.workspaces.emplace_back(GM_ADDR("workspace"));
      kernel.workspace_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
    }
  }

  // Parse for tiler
  for (auto axis : graph.GetAllAxis()) {
    kernel.tiler.AddAxis(*axis);
  }

  for (auto size : graph.GetAllSizeVar()) {
    kernel.tiler.AddSizeVar(*size);
  }

  // Parse for tpipe
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Output>(node)) {
      continue;
    }

    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto output_index = ge::ascir::AscTensorUtils::Index(*output);
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);
      if (IsOps<Constant>(node)) {
        float const_value;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("value", const_value) != ge::GRAPH_SUCCESS) {
          std::cout<<"GetAttrValue const value faild:"<<std::endl;
        }
        std::cout<<"const value:"<<const_value<<std::endl;
        kernel.tpipe.AddTensor(*output, const_value, tensor_name);
      } else if (IsOps<IndexExpr>(node)) {
        int64_t size_id;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("expr", size_id) != ge::GRAPH_SUCCESS) {
          std::cout<<"GetAttrValue index expr faild:"<<std::endl;
        }
        std::cout<<"size_id:"<<size_id<<std::endl;
        // todo index在Expression上是指什么？  暂时按照AddSizeVar顺序
        auto all_sizevar = graph.GetAllSizeVar();
        kernel.tpipe.AddTensor(*output, all_sizevar.at(size_id)->expr, tensor_name);
      } else if (IsWorkspaceTensor(*output)) {
        continue;  // has same id with workspace, add tensor by store node(workspace`s in node)
      } else {
        kernel.tpipe.AddTensor(*output, tensor_name);
      }
    }
  }

  // Parse for loop
  kernel.root_loop.ConstructFromNodes(graph.GetAllNodes());

  return kernel;
}

std::string Kernel::Generate(const std::string &impl_graph_name) {
  stringstream ss;

  ss << this->TilingKeyFuncDeclare(impl_graph_name) <<  " {" << std::endl;

  for (auto& [id, axis]: tiler.axis) {
    if (IsInner(axis)) {
      continue;
    }

    if (IsOuter(axis)) {
      ss << tiler.GenAxisSizeNew(axis.split_pair_other_id);
    }
    ss << tiler.GenAxisSizeNew(id);
  }

  ss << this->tiler.BlockOutterAxisDefine();
  ss << std::endl;

  ss << this->GlobalTensorInit();
  ss << std::endl;
  ss << this->LocalTensorQueBufAlloc();

  ss << this->root_loop.Generate(this->tiler, this->tpipe);

  ss << "}" << std::endl;

  return ss.str();
}

std::string Kernel::IncludeAndDefines(const std::string &graph_name) {
  std::stringstream ss;

  ss << "#include \"kernel_operator.h\"" << std::endl;
  ss << "#include \"" << CamelToLowerSneak(graph_name) << "_tiling_data.h\"" << std::endl;
  ss << std::endl;
  ss << "using namespace AscendC;" << std::endl;
  ss << std::endl;

  const static string ascendc_api_extend = {
    #include "ascendc_api_extend_text.h"
  };

  ss << ascendc_api_extend << std::endl;

  return ss.str();
}

std::string Kernel::KernelFunctionDeclare() const {
  const char* flags[] = {"extern \"C\"", "__global__", "__aicore__"};
  const char* return_type = "void";

  std::stringstream ss;
  for (auto flag : flags) {
    ss << flag << " ";
  }
  ss << return_type << " ";
  ss << CamelToLowerSneak(name) << "(";
  for (auto& input : this->inputs) {
    ss << input.AsArg() << ", ";
  }
  for (auto& output : this->outputs) {
    ss << output.AsArg() << ", ";
  }
  ss << this->workspace_arg.AsArg() << ", ";
  ss << this->tiler.tiling_data.AsArg();
  ss << ")";
  return ss.str();
}

std::string Kernel::GenKernelFuncByTilingKey(const std::vector<ascir::ImplGraph>& impl_graphs) const {
  std::stringstream ss;
  ss << KernelFunctionDeclare() <<  " {" << std::endl;

  for (uint32_t i = 0; i < impl_graphs.size(); i++) {
    ss << (i == 0 ? "  if " : " else if ") << "(t.tiling_key == " << std::to_string(i) << ") {" << std::endl;
    ss << "    " << CamelToLowerSneak(impl_graphs[i].GetName()) << "(";
    for (auto& input : this->inputs) {
      ss << input.Str() << ", ";
    }
    for (auto& output : this->outputs) {
      ss << output.Str() << ", ";
    }
    ss << this->workspace_arg.Str() << ", ";
    ss << this->tiler.tiling_data.Str();
    ss << ");" << std::endl;
    ss << "  }";
  }
  ss << std::endl << "}" << std::endl;
  return ss.str();
}
