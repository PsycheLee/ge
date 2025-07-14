#include "codegen_kernel.h"

#include <sstream>
#include <functional>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call/api_call_factory.h"
#include "ascir_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

using namespace std;
using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;
using namespace ascgen_utils;

namespace {
constexpr size_t kSingleAxisSize = 1U;
constexpr size_t kDoubleAxisSize = 2U;
constexpr size_t kAxisSizeThree = 3U;
constexpr size_t kAxisSizeFour = 4U;
constexpr size_t kAxisIndex0 = 0U;
constexpr size_t kAxisIndex1 = 1U;
constexpr size_t kAxisIndex2 = 2U;
constexpr size_t kAxisIndex3 = 3U;
constexpr size_t kDoubleTileAxisSize = 2;
constexpr uint64_t kStrideOne = 1U;
constexpr int32_t UB_ALIGN_SIZE = 32;
static constexpr uint64_t kDmaMaxLen = 2U;
const std::string kEnCache = "enable_cache";
const std::string kEnCacheA = "dis_enable_cache_a";
const std::string kEnCacheR = "dis_enable_cache_r";
constexpr int64_t kMaxGroupPerCompileUnit = 5;
constexpr uint32_t kFuncIdBegin = 20000000U;
constexpr const char kInputTensorDescName[] = "input_tensor_desc";
constexpr const char kOutputTensorDescName[] = "output_tensor_desc";
}  // namespace

std::ostream &operator<<(std::ostream &os, const Code &obj) {
  return os << obj.Str();
}

Type::Type(const string &type_name) : name(type_name) {}

std::string Type::Str() const {
  return name;
}

Variable::Variable(const Type &var_type, const string &var_name) : type(var_type), name(var_name) {}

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

std::string Variable::Assign(std::string &value) const {
  std::stringstream ss;
  ss << name << " = " << value << ";";
  return ss.str();
}

Axis::Axis(const ascir::Axis &axis)
    : ascir::Axis(axis),
      Variable(kIntT, axis.name),
      loop_size(Variable(kIntT, axis.name + "_loop_size")),
      elem_size(axis.name + "_elem_size"),
      actual_size(axis.name + "_actual_size"),
      axis_size(axis.name + "_axis_size"),
      tail_size(axis.name + "_tail_size"),
      size_expr(ge::Symbol(axis.size.Str().get())) {}

Status Tensor::DtypeName(ge::DataType dtype, std::string &dtype_name) {
  static const std::string kTypeNames[] = {
      [ge::DT_FLOAT] = "float",     [ge::DT_FLOAT16] = "half",    [ge::DT_INT8] = "int8_t",
      [ge::DT_INT32] = "int32_t",   [ge::DT_UINT8] = "uint8_t",   "",
      [ge::DT_INT16] = "int16_t",   [ge::DT_UINT16] = "uint16_t", [ge::DT_UINT32] = "uint32_t",
      [ge::DT_INT64] = "int64_t",   [ge::DT_UINT64] = "uint64_t", [ge::DT_DOUBLE] = "",
      [ge::DT_BOOL] = "uint8_t",    [ge::DT_STRING] = "",         [ge::DT_DUAL_SUB_INT8] = "",
      [ge::DT_DUAL_SUB_UINT8] = "", [ge::DT_COMPLEX64] = "",      [ge::DT_COMPLEX128] = "",
      [ge::DT_QINT8] = "",          [ge::DT_QINT16] = "",         [ge::DT_QINT32] = "",
      [ge::DT_QUINT8] = "",         [ge::DT_QUINT16] = "",        [ge::DT_RESOURCE] = "",
      [ge::DT_STRING_REF] = "",     [ge::DT_DUAL] = "",           [ge::DT_VARIANT] = "",
      [ge::DT_BF16] = "bfloat16",   [ge::DT_UNDEFINED] = "",      [ge::DT_INT4] = "int4_t",
      [ge::DT_UINT1] = "",          [ge::DT_INT2] = "",           [ge::DT_UINT2] = "",
      [ge::DT_COMPLEX32] = "",
  };
  GE_CHK_BOOL_RET_STATUS((dtype < (sizeof(kTypeNames) / sizeof(kTypeNames[0])) && kTypeNames[dtype] != ""), ge::FAILED,
                         "Codegen unsupported data type:%d", static_cast<int32_t>(dtype));
  dtype_name = kTypeNames[dtype];
  return ge::SUCCESS;
}

const Type Tensor::GlobalTensorTypes(std::string &dtype_name) {
  return Type("GlobalTensor<" + dtype_name + ">");
}

const Type Tensor::LocalTensorTypes(std::string &dtype_name) {
  return Type("LocalTensor<" + dtype_name + ">");
}

Tensor::Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const std::string &tensor_name)
    : Variable((ge::ascir::AscTensorUtils::IsConstTensor(tensor))                ? Type(dtype_name)
               : (tensor.attr.mem.alloc_type == ge::AllocType::kAllocTypeGlobal) ? GlobalTensorTypes(dtype_name)
                                                                                 : LocalTensorTypes(dtype_name),
               (ge::ascir::AscTensorUtils::IsConstTensor(tensor)) ? ("scalar_" + to_string(tensor.attr.mem.tensor_id))
               : (tensor.attr.mem.alloc_type == ge::AllocType::kAllocTypeGlobal)
                   ? ("global_" + to_string(tensor.attr.mem.tensor_id))
                   : ("local_" + to_string(tensor.attr.mem.tensor_id))),
      id(tensor.attr.mem.tensor_id),
      reuse_id(tensor.attr.mem.reuse_id),
      dtype(tensor.attr.dtype),
      alloc_type(tensor.attr.mem.alloc_type),
      position(tensor.attr.mem.position),
      axis(tensor.attr.axis),
      axis_size(tensor.attr.repeats),
      axis_strides(tensor.attr.strides),
      vectorized_axis(tensor.attr.vectorized_axis),
      vectorized_strides(tensor.attr.vectorized_strides),
      que_id(tensor.attr.que.id),
      buf_id(tensor.attr.buf.id),
      size(this->name + "_size"),
      actual_size(this->name + "_actual_size"),
      que_depth(this->name + "_que_depth"),
      que_buf_num(this->name + "_que_buf_num"),
      ub_scalar_name(this->name + "_ub_scalar"),
      que_share_offset("q" + std::to_string(tensor.attr.que.id) + "_reuse" + std::to_string(tensor.attr.mem.reuse_id) +
                       "_offset"),
      const_value(""),
      const_value_expr(ge::Symbol(0)),
      que_depth_value(tensor.attr.que.depth),
      que_buf_num_value(tensor.attr.que.buf_num),
      merge_scope(tensor.attr.opt.merge_scope),
      is_constant(ge::ascir::AscTensorUtils::IsConstTensor(tensor)) {
  (void)tensor_name;
}

Tensor::Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const ascir::SizeExpr &value,
               const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value_expr = value;
  this->is_constant = true;
}

Tensor::Tensor(const std::string &value, const ascir::TensorAttr &tensor, std::string &dtype_name,
               const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value = value;
  this->is_constant = true;
}

Status Tensor::Init() {
  for (auto vec_axis : this->vectorized_axis) {
    auto pos = std::find(this->axis.begin(), this->axis.end(), vec_axis);
    GE_ASSERT_TRUE((pos != this->axis.end()), "Codegen vectorized axis[%ld] not found", vec_axis);
    this->vectorized_axis_pos.push_back(pos - this->axis.begin());
  }

  // repeates 大于0的时候, 先初始化is_ub_scalar为true, 如有有其一repeate不是One, 则赋值为false, 认为不是ub_scalar场景
  is_ub_scalar = (this->axis_size.size() > 0U);
  for (auto &repeate : this->axis_size) {
    if (repeate != One) {
      is_ub_scalar = false;
      break;
    }
  }

  GELOGD("t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s, is_ub_scalar:%d",
         name.c_str(), VectorToStr(this->axis).c_str(), VectorToStr(this->axis_size).c_str(),
         VectorToStr(this->axis_strides).c_str(), VectorToStr(this->vectorized_axis).c_str(),
         VectorToStr(this->vectorized_axis_pos).c_str(), VectorToStr(this->vectorized_strides).c_str(),
         static_cast<int32_t>(is_ub_scalar));

  return ge::SUCCESS;
}

Status Tensor::InitUbScalar(std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "data type:%d failed",
                    static_cast<int32_t>(this->dtype));
  ss << ub_scalar_name << " = ";
  ss << name << ".GetValue(0);" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status Tensor::DefineUbScalar(std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "data type:%d failed",
                    static_cast<int32_t>(this->dtype));
  ss << dtype_name << " " << ub_scalar_name << ";" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status Tensor::SetGlobalBuffer(GM_ADDR global, const std::string &offset, std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(this->dtype));

  if (!offset.empty() && offset != "0") {
    ss << name << ".SetGlobalBuffer("
       << "(__gm__ " << dtype_name << "*)((__gm__ uint8_t*)(" << global << ") + (" << offset << ")));";
  } else {
    ss << name << ".SetGlobalBuffer("
       << "(__gm__ " << dtype_name << "*)" << global << ");";
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status codegen::PositionValue(ascir::Position position, std::string &result) {
  static std::unordered_map<size_t, std::string> position_values = {
    {static_cast<size_t>(ge::Position::kPositionGM), "TPosition::GM"},
    {static_cast<size_t>(ge::Position::kPositionVecIn), "TPosition::VECIN"},
    {static_cast<size_t>(ge::Position::kPositionVecCalc), "TPosition::VECCALC"},
    {static_cast<size_t>(ge::Position::kPositionVecOut), "TPosition::VECOUT"}
  };

  auto it = position_values.find(static_cast<size_t>(position));
  if (it == position_values.end()) {
    GELOGE(ge::FAILED, "Codegen position value[%d] invalid", static_cast<int32_t>(position));
    return ge::FAILED;
  }

  result = it->second;
  return ge::SUCCESS;
}

MergeScope::MergeScope(ascir::MergeScopeId merge_scope_id, ascir::Position pos)
    : id(merge_scope_id),
      position(pos),
      size("m" + to_string(merge_scope_id) + "_size"),
      depth("m" + to_string(merge_scope_id) + "_que_depth"),
      buf_num("m" + to_string(merge_scope_id) + "_que_buf_num") {}

TQue::TQue(ascir::QueId que_id, ascir::Position pos, std::string &position_name)
    : Variable(Type("TQue<" + position_name + ", " + "1>"), "q" + to_string(que_id)),
      id(que_id),
      position(pos),
      size(this->name + "_size"),
      depth(this->name + "_depth"),
      buf_num(this->name + "_buf_num"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

TQue::TQue(ascir::QueId que_id, ascir::Position src_position, const std::string &src_position_name,
           const std::string &dst_position_name)
    : Variable(Type("TQueBind<" + src_position_name + ", " + dst_position_name + ", 1>"), "q" + to_string(que_id)),
      id(que_id),
      position(src_position),
      size(this->name + "_size"),
      depth(this->name + "_depth"),
      buf_num(this->name + "_buf_num"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

std::string TQue::AllocBuf(const bool with_define) const {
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

std::string TQue::DequeBuf(const bool is_unit_first) const {
  stringstream ss;
  if (is_unit_first) {
    ss << this->buf.AsArg() << " = " << this->name << ".DeQue<uint8_t>();" << std::endl;
  } else {
    ss << this->buf.name << " = " << this->name << ".DeQue<uint8_t>();" << std::endl;
  }
  return ss.str();
}

TBuf::TBuf(ascir::BufId buf_id, const ascir::Position pos, std::string &position_name)
    : Variable(Type("TBuf<" + position_name + ">"), "b" + to_string(buf_id)),
      id(buf_id),
      position(pos),
      size(this->name + "_size"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

std::string TBuf::AllocBuf() const {
  stringstream ss;
  ss << this->buf.AsArg() << " = " << this->name << ".Get<uint8_t>();";
  return ss.str();
}

std::string TBuf::AllocBuf(std::string buf_name, std::string dtype_name) const {
  stringstream ss;
  ss << "LocalTensor<" << dtype_name << "> " << buf_name << " = " << this->name << ".Get<" << dtype_name << ">();";
  return ss.str();
}

Tiler::Tiler(const std::string &tiling_data_type, const std::string &tiling_data_name)
    : tiling_data(Type{tiling_data_type}, tiling_data_name), gm_tiling(kGmAddrT, "gm_tiling"), block_dim("block_dim") {}

std::string Tiler::Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                          const std::vector<ascir::SizeExpr> &strides) const {
  std::stringstream ss;
  bool is_first = true;

  for (auto iter = axis.begin(); iter != axis.end(); ++iter) {
    bool is_from = false;
    for (auto ca : current_axis) {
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

std::string Tiler::TensorVectorizedOffset(const std::vector<ascir::AxisId> &current_axis, const Tensor &tensor) const {
  std::vector<ascir::AxisId> current_vectorized_axis;
  for (auto a : current_axis) {
    if (find(tensor.vectorized_axis.begin(), tensor.vectorized_axis.end(), a) != tensor.vectorized_axis.end()) {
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

uint32_t codegen::Tiler::GetTilingCaseId() const {
  return this->tiling_case_id;
}

void codegen::Tiler::SetTilingCaseId(uint32_t tilingCaseId) {
  this->tiling_case_id = tilingCaseId;
}

Status codegen::Tiler::AddAxis(const ascir::Axis &axis) {
  auto [new_axis, insert_success] = this->axis_map.emplace(axis.id, codegen::Axis(axis));
  (void)new_axis;
  if (!insert_success) {
    GELOGE(ge::FAILED, "Codegen insert axis[%ld] fail", axis.id);
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

static bool GetSplitBAttr(const Tiler *tiler, const Axis &axis) {
  if (axis.type == ascir::Axis::Type::kAxisTypeTileInner || axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
    return true;
  }
  if (axis.type == ascir::Axis::Type::kAxisTypeInvalid) {
    return false;
  }
  for (const auto from : axis.from) {
    auto from_axis = tiler->GetAxis(from);
    if (GetSplitBAttr(tiler, from_axis)) {
      return true;
    }
  }
  return false;
}

void codegen::Tiler::AddAxisSplitBAttr() {
  for (auto &[id, cur_axis] : axis_map) {
    (void)id;
    cur_axis.is_split_b = GetSplitBAttr(this, cur_axis);
  }
}

static const bool IsOuter(const ascir::Axis &axis) {
  return (axis.type == ascir::Axis::Type::kAxisTypeBlockOuter || axis.type == ascir::Axis::Type::kAxisTypeTileOuter);
}

static const bool IsInner(const ascir::Axis &axis) {
  return (axis.type == ascir::Axis::Type::kAxisTypeBlockInner || axis.type == ascir::Axis::Type::kAxisTypeTileInner);
}

static const bool IsTileInner(const ascir::Axis &axis) {
  return (axis.type == ascir::Axis::Type::kAxisTypeTileInner);
}

const bool Tiler::IsFrom(ascir::AxisId src, ascir::AxisId dst) const {
  if (src == dst) {
    return true;
  }

  const auto &axis = this->GetAxis(src);
  for (const auto &from : axis.from) {
    if (from == dst || IsFrom(from, dst)) {
      return true;
    }
  }

  return false;
}

const bool Tiler::HasSameOriginAxis(ascir::AxisId src, ascir::AxisId dst) const {
  std::set<ascir::AxisId> src_origins;
  std::set<ascir::AxisId> dst_origins;
  std::function<void(int, std::set<ascir::AxisId> &)> func = [&](int current_axis_id,
                                                                 std::set<ascir::AxisId> &origin_ids) {
    const auto &axis = this->GetAxis(current_axis_id);
    for (const auto &from : axis.from) {
      if (this->GetAxis(from).type == Axis::Type::kAxisTypeOriginal) {
        origin_ids.insert(from);
      } else {
        func(from, origin_ids);
      }
    }
  };

  func(src, src_origins);
  func(dst, dst_origins);

  for (auto id : src_origins) {
    if (dst_origins.count(id)) {
      return true;
    }
  }
  return false;
}

std::string codegen::Tiler::Size(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  std::string const_expr_str = std::string(size.Str().get());
  if (size.IsConstExpr()) {
    return (const_expr_str.find("Rational") != std::string::npos) ? "(ConvertToUint32(" + const_expr_str + "))"
                                                                  : const_expr_str;
  }
  std::string str_ret = std::string((size.Replace(this->sizes)).Str().get());
  return (using_int_tiling_data || str_ret.find("Rational") != std::string::npos) ? "(ConvertToUint32(" + str_ret + "))"
                                                                                  : str_ret;
}

std::string codegen::Tiler::ActualSize(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  auto replace_actual = size.Replace(this->actual_sizes);
  std::string str_ret = std::string((replace_actual.Replace(this->sizes)).Str().get());
  return (using_int_tiling_data || str_ret.find("Rational") != std::string::npos) ? "(ConvertToUint32(" + str_ret + "))"
                                                                                  : str_ret;
}

std::string Tiler::TensorActualSize(const Tensor &tensor) const {
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }

  stringstream ss;
  int64_t count = 0;
  for (size_t i = 0; i < tensor.vectorized_axis.size(); i++) {
    auto &axis = this->GetAxis(tensor.vectorized_axis[i]);
    auto &stride = tensor.vectorized_strides[i];
    if (stride == 0) {
      continue;
    }

    if (count >= 1) {
      ss << " + ";
    }

    ss << "(" + axis.actual_size.Str() + " - 1)";
    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
    count++;
  }

  ss << ((ss.str().size() == 0u) ? "1" : " + 1");
  return ss.str();
}

std::string Tiler::TensorVectorizedSize(const Tensor &tensor) const {
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }
  stringstream ss;
  std::string blk_align;
  (void)KernelUtils::BlkAlign(tensor.dtype, blk_align);
  ss << blk_align << "(";
  int64_t count = 0;
  for (size_t i = 0; i < tensor.vectorized_axis.size(); i++) {
    auto axis_pos = tensor.vectorized_axis_pos[i];
    auto axis_size = tensor.axis_size[axis_pos];
    auto &stride = tensor.vectorized_strides[i];
    if (stride == 0) {
      continue;
    }
    if (count >= 1) {
      ss << " + ";
    }
    ss << "(" + this->Size(axis_size) + " - 1)";
    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
    count++;
  }

  ss << ((ss.str().size() == 0u) ? "1" : " + 1)");  // stride全为0的ub_scalar场景, size返回1
  return ss.str();
}

const Axis &Tiler::GetAxis(const ascir::AxisId id) const {
  auto iter = this->axis_map.find(id);
  if (iter == this->axis_map.end()) {
    GELOGE(ge::FAILED, "Codegen axis[%ld] not found", id);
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

std::string codegen::Tiler::GenAxisSizeNew(const ascir::AxisId id) const {
  stringstream ss;

  const auto &axis = this->GetAxis(id);
  bool is_reduce_block = axis.type == ascir::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1;
  if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
    ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
    ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  } else if (IsOuter(axis) && !is_reduce_block) {
    const auto &from = this->GetAxis(axis.from[0]);
    const auto &inner = this->GetAxis(axis.split_pair_other_id);
    ss << "const " << axis.axis_size.AsArg() << " = " << from.loop_size.Str() << " / " << inner.axis_size.Str() << ";"
       << endl;
    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << " + (" << inner.tail_size << " > 0);"
       << endl;
  } else if (IsInner(axis)) {
    const auto &from = this->GetAxis(axis.from[0]);
    ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
    ss << "const " << axis.tail_size.AsArg() << " = " << from.loop_size << " % " << axis.axis_size << ";" << endl;
  } else if (axis.type == ascir::Axis::Type::kAxisTypeMerged || is_reduce_block) {
    ss << "const " << axis.axis_size.AsArg() << " = ";
    for (const auto &f : axis.from) {
      ss << this->GetAxis(f).loop_size.Str() << " * ";
    }
    ss << "1;" << endl;

    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
    ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  }

  return ss.str();
}

std::string codegen::Tiler::GenInnerLoopSizeAndActualSize(const ascir::AxisId id, const ascir::AxisId loop_axis,
                                                          bool is_need_divide_sum, bool is_define) const {
  stringstream ss;

  auto axis = this->GetAxis(id);
  if (!IsInner(axis)) {
    return "";
  }

  if (IsFrom(loop_axis, axis.split_pair_other_id)) {
    auto outter = this->GetAxis(axis.split_pair_other_id);
    ss << (is_define ? axis.actual_size.AsArg() : axis.actual_size.Str()) << " = " << outter.Str() << " < "
       << outter.axis_size << " ? " << axis.axis_size.Str() << " : " << axis.tail_size.Str() << ";" << endl;
    ss << (is_define ? axis.loop_size.AsArg() : axis.loop_size.Str()) << " = " << axis.actual_size.Str() << ";" << endl;
    if (is_need_divide_sum && IsTileInner(axis)) {
      ss << "is_last_inner_block_tail" << " = (" << axis.actual_size.Str() << " == " << axis.tail_size.Str() << ");"
         << endl;
    }

    ge::Expression actual_size = ge::Symbol(axis.actual_size.name.c_str());
    this->actual_sizes.emplace_back(std::make_pair(axis.size_expr, actual_size));
  }

  return ss.str();
}

std::string codegen::Tiler::CalcFromAxis(const ascir::AxisId id, bool is_define) const {
  stringstream ss;
  auto axis = this->GetAxis(id);
  if (IsInner(axis)) {
    auto from = this->GetAxis(axis.from[0]);
    auto peer = this->GetAxis(axis.split_pair_other_id);
    ss << (is_define ? from.AsArg() : from.Str()) << " = " << peer.Str() << " * " << this->Size(axis.size) << " + "
       << axis.Str() << ";" << std::endl;
    ss << this->CalcFromAxis(from.id, is_define);
  } else if (axis.type == Axis::Type::kAxisTypeMerged) {
    for (size_t i = 0; i < axis.from.size(); i++) {
      auto &from = this->GetAxis(axis.from[i]);
      ss << (is_define ? from.AsArg() : from.Str()) << " = " << axis.Str();
      ss << " / ";
      ss << "(";
      for (size_t j = i + 1; j < axis.from.size(); j++) {
        ss << this->GetAxis(axis.from[j]).loop_size << " * ";
      }
      ss << "1)";
      ss << " % " << this->GetAxis(axis.from[i]).loop_size << ";" << std::endl;
    }
    for (auto from : axis.from) {
      ss << this->CalcFromAxis(from, is_define);
    }
  }

  return ss.str();
}

void codegen::Tiler::BlockOutterAxisDefine(const ascir::AxisId id, std::stringstream &ss) {
  auto axis = this->GetAxis(id);
  if (IsInner(axis)) {
    return;
  }
  for (size_t i = 0; i < axis.from.size(); i++) {
    auto &from = this->GetAxis(axis.from[i]);
    ss << from.AsArg() << " = " << axis.Str();
    ss << " / (";
    for (size_t j = i + 1; j < axis.from.size(); j++) {
      ss << this->GetAxis(axis.from[j]).loop_size << " * ";
    }
    ss << "1)";
    ss << " % " << this->GetAxis(axis.from[i]).loop_size << ";" << std::endl;
    if (from.type == Axis::Type::kAxisTypeMerged) {
      BlockOutterAxisDefine(axis.from[i], ss);
    }
  }
}

std::string codegen::Tiler::BlockOutterAxisDefine() {
  stringstream code;

  code << this->block_dim.Define("GetBlockIdx()") << std::endl;

  code << "if (" << this->block_dim.name << " >= " << tiling_data.name << ".block_dim) { " << std::endl
       << "  return;" << std::endl << "}" << std::endl;

  for (auto &[id, axis] : this->axis_map) {
    (void)id;
    if (axis.type != ascir::Axis::Type::kAxisTypeBlockOuter) {
      continue;
    }

    stringstream axis_value;
    axis_value << this->block_dim.name << " % " << axis.loop_size;
    code << axis.Define(axis_value.str(), true);
    code << " " << std::endl;
    if (axis.from.size() > 1) {
      BlockOutterAxisDefine(id, code);
    }
  }

  return code.str();
}

std::string KernelUtils::Max() {
  return "KernelUtils::Max";
}

std::string KernelUtils::Sum() {
  return "KernelUtils::Sum";
}

Status KernelUtils::BlkNum(ge::DataType dtype, std::string &result) {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(dtype));
  ss << "KernelUtils::BlkNum<" << dtype_name << ">";
  result = ss.str();
  return ge::SUCCESS;
}

Status KernelUtils::BlkAlign(ge::DataType dtype, std::string &result) {
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(dtype));
  result = "KernelUtils::BlkAlign<" + dtype_name + ">";
  return ge::SUCCESS;
}

std::string KernelUtils::SizeAlign() {
  return "KernelUtils::SizeAlign";
}

std::string KernelUtils::FindNearestPower2() {
  return "KernelUtils::FindNearestPower2";
}

TPipe::TPipe(const std::string &tpipe_name, const Tiler &tpipe_tiler)
    : Variable(Type{"TPipe"}, tpipe_name), tiler(tpipe_tiler), tmp_buf(Type{"LocalTensor<uint8_t>"}, "tmp_buf") {}

Status TPipe::AddTensor(const Tensor &tensor) {
  auto [ret, is_insert1] = this->tensors.emplace(tensor.id, tensor);
  GE_CHK_BOOL_RET_STATUS(is_insert1, ge::FAILED, "Codegen tensor[%ld,%s] is already added", tensor.id,
                         tensor.name.c_str());

  auto &t = ret->second;
  if (t.merge_scope != ge::kIdNone &&
      (t.alloc_type == ge::AllocType::kAllocTypeQueue || t.alloc_type == ge::AllocType::kAllocTypeBuffer)) {
    auto merge_scope = this->merge_scopes.find(t.merge_scope);
    if (merge_scope == this->merge_scopes.end()) {
      auto [new_scope, is_insert2] = this->merge_scopes.emplace(t.merge_scope, MergeScope{t.merge_scope, t.position});
      GE_CHK_BOOL_RET_STATUS(is_insert2, ge::FAILED, "Codegen emplace merge_scope [%ld] failed", t.merge_scope);
      new_scope->second.tensors.push_back(t.id);
    } else {
      GE_CHK_BOOL_RET_STATUS(merge_scope->second.position == t.position, ge::FAILED,
                             "Merge scope for tensor[%s] position mismatch between %d and %d", t.name.c_str(),
                             static_cast<int32_t>(t.position), static_cast<int32_t>(merge_scope->second.position));
      merge_scope->second.tensors.push_back(t.id);
    }
  }

  if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
    GE_CHK_BOOL_RET_STATUS(t.que_id != ge::kIdNone, ge::FAILED, "Codegen tensor[%ld,%s] queue is none", t.id,
                           t.name.c_str());

    TQue *que = nullptr;
    auto iter = this->ques.find(t.que_id);
    if (iter == this->ques.end()) {
      std::string position;
      GE_CHK_STATUS_RET(PositionValue(t.position, position), "Codegen get position value failed");
      // 如果qid被非load->store的load复用，则不能使用TQueBind
      bool need_que_bind = (load_store_qids.find(t.que_id) != load_store_qids.cend()) &&
                           (non_load_store_qids.find(t.que_id) == non_load_store_qids.cend());
      if (need_que_bind) {
        std::string dst_position;
        GE_CHK_STATUS_RET(PositionValue(ge::Position::kPositionVecOut, dst_position),
                          "Codegen get position value failed");
        auto [new_que, is_insert3] = this->ques.emplace(t.que_id, TQue{t.que_id, t.position, position, dst_position});
        GE_CHK_BOOL_RET_STATUS(is_insert3, ge::FAILED, "Codegen emplace que [%ld] failed", t.que_id);
        que = &new_que->second;
      } else {
        auto [new_que, is_insert4] = this->ques.emplace(t.que_id, TQue{t.que_id, t.position, position});
        GE_CHK_BOOL_RET_STATUS(is_insert4, ge::FAILED, "Codegen emplace que [%ld] failed", t.que_id);
        que = &new_que->second;
      }
    } else {
      que = &iter->second;
    }

    if (t.merge_scope != ge::kIdNone) {
      que->merge_scopes.insert(t.merge_scope);
    } else {
      que->not_merge_tensors.insert(t.id);
    }
    que->share_group[t.reuse_id].push_back(t.id);
  } else if (t.alloc_type == ge::AllocType::kAllocTypeBuffer) {
    GE_CHK_BOOL_RET_STATUS(t.buf_id != ge::kIdNone, ge::FAILED, "Codegen tensor[%ld,%s] buffer is none", t.id,
                           t.name.c_str());

    TBuf *buf = nullptr;
    auto iter = this->bufs.find(t.buf_id);
    if (iter == this->bufs.end()) {
      std::string position;
      GE_CHK_STATUS_RET(PositionValue(t.position, position), "Codegen get position value failed");
      auto [new_buf, is_insert5] = this->bufs.emplace(t.buf_id, TBuf{t.buf_id, t.position, position});
      GE_CHK_BOOL_RET_STATUS(is_insert5, ge::FAILED, "Codegen emplace tbuf [%ld] failed", t.buf_id);
      buf = &new_buf->second;
    } else {
      buf = &iter->second;
    }

    GE_CHK_BOOL_RET_STATUS(buf->position == t.position, ge::FAILED,
                           "Codegen buf position mismatch for tensor[%s] between %d and %d", t.name.c_str(),
                           static_cast<int32_t>(t.position), static_cast<int32_t>(buf->position));

    if (t.merge_scope != ge::kIdNone) {
      buf->merge_scopes.insert(t.merge_scope);
    } else {
      buf->not_merge_tensors.insert(t.id);
    }
  }

  return ge::SUCCESS;
}

Status TPipe::AddTensor(const ascir::TensorAttr &tensor_attr, const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));
  Tensor tensor(tensor_attr, dtype_name, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");
  return ge::SUCCESS;
}

Status TPipe::AddTensor(const std::string &const_value, const ascir::TensorAttr &tensor_attr,
                        const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));

  // const_value预处理
  std::string pre_process_value;
  GE_CHK_STATUS_RET(ascgen_utils::ScalarValuePreProcess(const_value, dtype_name, pre_process_value),
                    "Scalar value pre process failed, ori_value:%s, dtype:%s", const_value.c_str(), dtype_name.c_str());
  GELOGD("ori_value:%s, dtype:%s, pre_process_value:%s", const_value.c_str(), dtype_name.c_str(),
         pre_process_value.c_str());
  Tensor tensor(pre_process_value, tensor_attr, dtype_name, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");

  return ge::SUCCESS;
}

Status TPipe::AddTensor(const ascir::TensorAttr &tensor_attr, const ascir::SizeExpr &const_value,
                        const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));
  Tensor tensor(tensor_attr, dtype_name, const_value, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");

  return ge::SUCCESS;
}

Status Kernel::OutputTensorIsUbScalar(const ascir::NodeView &node, bool &is_ub_scalar) const {
  is_ub_scalar = true;
  auto desc = node->GetOpDesc();
  for (auto output : node->outputs()) {
    auto output_index = ge::ascir::AscTensorUtils::Index(*output);
    auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);

    auto tensor_val_name = GenValidName(tensor_name);
    std::string dtype_name;
    GE_CHK_STATUS_RET(Tensor::DtypeName(output->attr.dtype, dtype_name), "Codegen get data type:%d failed",
                      static_cast<int32_t>(output->attr.dtype));
    Tensor tensor(*output, dtype_name, tensor_val_name);
    GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");

    if (!tensor.is_ub_scalar) {
      is_ub_scalar = false;
      break;
    }
  }

  GELOGI("node:%s, output tensor is_ub_scalar:%d", node->GetNamePtr(), static_cast<int32_t>(is_ub_scalar));

  return ge::SUCCESS;
}

Status Kernel::ParseOptimizeInfo(const ascir::NodeView &node, ascir::TensorId id) {
  // 如果是reduce节点，强制设置是非ub_scalar场景
  std::set<std::string> force_non_ub_scalar = {Max::Type,  Sum::Type, Min::Type, Mean::Type,
                                               Prod::Type, Any::Type, All::Type};
  auto tensor_ptr = this->tpipe.GetTensor(id);
  GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
  auto &t = *tensor_ptr;
  t.is_ub_scalar = (force_non_ub_scalar.count(node->GetType()) > 0U) ? false : t.is_ub_scalar;
  // 遍历下游节点不是白名单, 则返回, 下游节点是白名单
  GELOGD("node:%s, tensor_id:%d, is_ub_scalar:%d", node->GetNamePtr(), static_cast<int32_t>(id),
         static_cast<int32_t>(t.is_ub_scalar));
  if (t.is_ub_scalar) {
    // 下游节点有其中之一输出tensor不是ub_scalar, 则本tensor需要生成get value
    bool a_tenor_of_next_node_is_not_ub_scalar = false;
    for (auto &out : node->outputs()) {
      if (out == nullptr) {
        continue;
      }
      for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
        auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
        bool is_ub_scalar;
        GE_CHK_STATUS_RET(OutputTensorIsUbScalar(next_node, is_ub_scalar));
        if (!is_ub_scalar) {
          a_tenor_of_next_node_is_not_ub_scalar = true;
          break;
        }
      }
      if (a_tenor_of_next_node_is_not_ub_scalar) {
        this->ub_scalar_tensors.emplace_back(id);
        break;
      }
    }

    t.need_gen_get_value_of_ub_scalar = a_tenor_of_next_node_is_not_ub_scalar;
    GELOGD("node:%s, tensor_id:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d", node->GetNamePtr(),
           static_cast<int32_t>(id), static_cast<int32_t>(t.is_ub_scalar),
           static_cast<int32_t>(t.need_gen_get_value_of_ub_scalar));
  }

  // todo: 解决load多引用场景，被store, vec 同时引用的缺少mte3到mte2的同步的问题,
  // 临时方案，从这里解析下是否该场景
  if (IsOps<Load>(node)) {
    bool link_to_store = false;
    bool link_to_vec = false;
    for (auto &out : node->outputs()) {
      GE_CHK_BOOL_RET_STATUS_NOLOG(out != nullptr, ge::SUCCESS);  // 节点悬空认为合法
      for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
        auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
        link_to_store = IsOps<Store>(next_node) ? true : link_to_store;
        link_to_vec = IsOps<Store>(next_node) ? link_to_vec : true;
      }
    }
    t.is_load_link_store_and_vec = link_to_store && link_to_vec;
    GELOGD("node:%s, tensor_id:%d, is_load_link_store_and_vec:%d", node->GetNamePtr(), static_cast<int32_t>(id),
           static_cast<int32_t>(t.is_load_link_store_and_vec));
  }

  return ge::SUCCESS;
}

const TQue* TPipe::GetQue(const ascir::QueId id) const {
  auto iter = this->ques.find(id);
  GE_CHK_BOOL_EXEC(iter != this->ques.end(), return nullptr, "Codegen que[%d] not found", id);
  return &iter->second;
}

const TBuf &TPipe::GetBuf(const ascir::BufId id) const {
  auto iter = this->bufs.find(id);
  if (iter == this->bufs.end()) {
    GELOGE(ge::FAILED, "Codegen buf[%d] not found", id);
    throw std::runtime_error("Buf not found " + to_string(id));
  }

  return iter->second;
}

const Tensor *TPipe::GetTensor(ascir::TensorId id) const {
  auto iter = tensors.find(id);
  GE_CHK_BOOL_EXEC(iter != tensors.end(), return nullptr, "Codegen tensor[%ld] not found", id);
  return &iter->second;
}

Tensor *TPipe::GetTensor(ascir::TensorId id) {
  auto iter = tensors.find(id);
  GE_CHK_BOOL_EXEC(iter != tensors.end(), return nullptr, "Codegen tensor[%ld] not found", id);
  return &iter->second;
}

Status TPipe::TensorAlloc(const Tensor &tensor, std::string &result) const {
  if (tensor.is_constant) {
    result = "";
    return ge::SUCCESS;
  }

  std::stringstream ss;
  ss << tensor.Define() << std::endl;

  const Variable *buf;
  if (tensor.alloc_type == ge::AllocType::kAllocTypeBuffer) {
    buf = &GetBuf(tensor.buf_id).buf;
  } else if (tensor.alloc_type == ge::AllocType::kAllocTypeQueue) {
    auto t_que = GetQue(tensor.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", tensor.que_id);
    buf = &t_que->buf;
  } else if (tensor.alloc_type == ge::AllocType::kAllocTypeGlobal) {
    buf = &tensor;
  } else {
    GELOGE(ge::FAILED, "Codegen tensor[%ld, %s] alloc type[%d] not supported", tensor.id, tensor.name.c_str(),
           static_cast<int32_t>(tensor.alloc_type));
    return ge::FAILED;
  }

  GE_CHK_BOOL_RET_STATUS(tensor.merge_scope == ge::kIdNone, ge::FAILED,
                         "Codegen tensor[%ld, %s] merge scope[%ld] not supported", tensor.id, tensor.name.c_str(),
                         tensor.merge_scope);

  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor.dtype));
  if (tensor.alloc_type == ge::AllocType::kAllocTypeQueue) {
    ss << tensor << " = " << *buf << "[" << tensor.que_share_offset << "]"
        << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
  } else {
    ss << tensor << " = " << *buf << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status TPipe::InitTQueBuffers(const TQue &que, std::string &result) const {
  stringstream ss;
  std::string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(ge::DT_UINT8, blk_align), "Codegen blk align failed");
  ss << this->name << "."
     << "InitBuffer(" << que << ", " << que.buf_num << ", " << blk_align << "(" << que.size << "));";
  result = ss.str();
  return ge::SUCCESS;
}

Status TPipe::InitTBufBuffer(const TBuf &buf, std::string &result) const {
  stringstream ss;
  std::string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(ge::DT_UINT8, blk_align), "Codegen blk align failed");
  ss << this->name << "."
     << "InitBuffer(" << buf << ", " << blk_align << "(" << buf.size << "));";
  result = ss.str();
  return ge::SUCCESS;
}

std::string TPipe::TensorSizeCalc() const {
  stringstream ss;

  for (auto &[id, t] : this->tensors) {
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
  auto t_ptr = GetTensor(id);
  GE_CHK_BOOL_EXEC(t_ptr != nullptr, return "", "t_ptr nullptr");
  auto &t = *t_ptr;
  ss << t.actual_size.DefineConst(this->tiler.TensorActualSize(t));
  ss << std::endl;

  return ss.str();
}

Status TPipe::MergeScopeSizeCalc(std::string &result) const {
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
        GELOGE(ge::FAILED, "Codegen tensor[%ld] not found", tid);
        return ge::FAILED;
      }

      if (tensor->second.alloc_type != ge::AllocType::kAllocTypeQueue &&
          tensor->second.alloc_type != ge::AllocType::kAllocTypeBuffer) {
        GELOGE(ge::FAILED, "Codegen tensor[%ld] is not alloc from que/buf", tid);
        return ge::FAILED;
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

      std::string dtype_name;
      GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                        static_cast<int32_t>(tensor->second.dtype));
      tensor_size_sum << tensor->second.size << " * " << "sizeof(" << dtype_name << ")";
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

  result = ss.str();
  return ge::SUCCESS;
}

Status TPipe::LocalTQueAlloc(std::string &result) const {
  stringstream ss;

  for (auto &[id, que] : this->ques) {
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
        GELOGE(ge::FAILED, "Codegen merge scope not found:%ld", mid);
        return ge::FAILED;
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
        GELOGE(ge::FAILED, "Codegen tensor not found:%ld", tid);
        return ge::FAILED;
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
        tensor_depth_max << ", ";
        tensor_bufnum_max << ", ";
      }

      std::string dtype_name;
      GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                        static_cast<int32_t>(tensor->second.dtype));
      tensor_size_max << tensor->second.size << " * sizeof(" << dtype_name << ")";
      tensor_depth_max << tensor->second.que_depth;
      tensor_bufnum_max << tensor->second.que_buf_num;
    }

    for (auto share_tensors : que.share_group) {
      if (share_tensors.second.size() <= 1) {  // 仅有1个tensor 不需要合并计算
        continue;
      }
      // 此处肯定不是第一个size
      tensor_size_max << ", ";
      // 多个tensor在一个que中且reuse id相同，需要计算reuse id相同这一组所有tensor size的综合
      bool is_first_share = true;
      for (auto tid : share_tensors.second) {
        auto tensor = this->tensors.find(tid);
        GE_ASSERT_TRUE(tensor != this->tensors.end(), "Codegen share tensor not found:%ld", tid);
        if (is_first_share) {
          is_first_share = false;
        } else {
          tensor_size_max << " + ";
        }
        std::string dtype_name;
        GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                          static_cast<int32_t>(tensor->second.dtype));
        tensor_size_max << tensor->second.size << " * sizeof(" << dtype_name << ")";
      }
    }

    tensor_size_max << ")";
    tensor_depth_max << ")";
    tensor_bufnum_max << ")";

    ss << que.size.DefineConst(tensor_size_max.str()) << std::endl;
    ss << que.buf_num.DefineConst(tensor_bufnum_max.str()) << std::endl;
    ss << que.Define() << std::endl;
    std::string init;
    GE_CHK_STATUS_RET(this->InitTQueBuffers(que, init), "Codegen init tque buffers failed");
    ss << init << std::endl;
    ss << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

std::string TPipe::TmpBufAlloc(const ascir::ImplGraph &graph) const {
  std::stringstream ss;
  std::unordered_map<int, ge::Expression> max_size;
  for (auto node : graph.GetAllNodes()) {
    std::unordered_map<int, ge::Expression> sum_size;
    for (auto tmp_buffer : node->attr.tmp_buffers) {
      auto it = sum_size.find(tmp_buffer.buf_desc.life_time_axis_id);
      if (it == sum_size.end()) {
        sum_size[tmp_buffer.buf_desc.life_time_axis_id] = tmp_buffer.buf_desc.size;
      } else {
        sum_size[tmp_buffer.buf_desc.life_time_axis_id] =
            sum_size[tmp_buffer.buf_desc.life_time_axis_id] + tmp_buffer.buf_desc.size;
      }
    }
    for (const auto &size : sum_size) {
      auto it = max_size.find(size.first);
      if (it == max_size.end()) {
        max_size[size.first] = ge::Symbol(0);
      }
      max_size[size.first] = ge::sym::Max(max_size[size.first], size.second);
    }
  }
  for (const auto &size : max_size) {
    ge::Expression final_size = ge::sym::Max(ge::Symbol(8192), size.second);
    std::string tmp_tbuf_name;
    std::string tmp_buf_name;
    if (size.first == -1) {
      tmp_tbuf_name = "tmp_tbuf";
      tmp_buf_name = this->tmp_buf.AsArg();
    } else {
      tmp_tbuf_name = "tmp_tbuf_" + std::to_string(size.first);
      tmp_buf_name = this->tmp_buf.AsArg() + "_" + std::to_string(size.first);
    }
    ss << "TBuf<TPosition::VECCALC> " << tmp_tbuf_name << ";" << std::endl;
    ss << "tpipe.InitBuffer(" << tmp_tbuf_name << ", ";
    ss << tiler.Size(final_size);
    ss << ");" << std::endl;
    ss << tmp_buf_name << " = " << tmp_tbuf_name << ".Get<uint8_t>();" << std::endl;
  }
  return ss.str();
}

Status TPipe::LocalTBufAlloc(std::string &result) const {
  stringstream ss;

  for (auto &[id, buf] : this->bufs) {
    stringstream tensor_size_max;
    tensor_size_max << KernelUtils::Max() << "(";

    bool is_first = true;
    for (auto mid : buf.merge_scopes) {
      auto merge_scope = this->merge_scopes.find(mid);
      if (merge_scope == this->merge_scopes.end()) {
        GELOGE(ge::FAILED, "Codegen merge scope not found:%ld", mid);
        return ge::FAILED;
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
      }

      tensor_size_max << merge_scope->second.size;
    }

    std::string reuse_dtype_name = "";
    std::vector<const Tensor *> reuse_buf_tensors;
    bool is_buf_reuse = true;
    for (auto tid : buf.not_merge_tensors) {
      auto tensor = this->tensors.find(tid);
      if (tensor == this->tensors.end()) {
        GELOGE(ge::FAILED, "Codegen tensor not found:%ld", tid);
        return ge::FAILED;
      }

      if (is_first) {
        is_first = false;
      } else {
        tensor_size_max << ", ";
      }

      std::string dtype_name;
      GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                        static_cast<int32_t>(tensor->second.dtype));
      if (is_buf_reuse) {
        if (reuse_dtype_name == "") {
          reuse_dtype_name = dtype_name;
        } else {
          if (reuse_dtype_name != dtype_name) {
            is_buf_reuse = false;
          }
        }
      }
      tensor_size_max << tensor->second.size << " * sizeof(" << dtype_name << ")";
      reuse_buf_tensors.push_back(&tensor->second);
    }
    if (reuse_buf_tensors.size() == 0) {
      is_buf_reuse = false;
    }
    tensor_size_max << ")";

    ss << buf.size.DefineConst(tensor_size_max.str()) << std::endl;
    ss << buf.Define() << std::endl;
    std::string init;
    GE_CHK_STATUS_RET(this->InitTBufBuffer(buf, init), "Codegen init tbuf buffer failed");
    ss << init << std::endl;
    if (!is_buf_reuse) {
      ss << buf.AllocBuf() << std::endl;
    } else {
      ss << buf.AllocBuf(reuse_buf_tensors[0]->name, reuse_dtype_name) << std::endl;
      reuse_buf_tensors[0]->no_need_realloc = true;
      for (int i = 1; i < reuse_buf_tensors.size(); i++) {
        reuse_buf_tensors[i]->no_need_realloc = true;
        ss << "LocalTensor<" << reuse_dtype_name << "> " << reuse_buf_tensors[i]->name << " = "
           << reuse_buf_tensors[0]->name << ";" << std::endl;
      }
    }
    ss << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status TPipe::LocalTensorQueBufAlloc(std::string &result) const {
  stringstream ss;
  std::string tmp;
  ss << this->TensorSizeCalc();
  ss << std::endl;
  GE_CHK_STATUS_RET(this->MergeScopeSizeCalc(tmp), "Codegen merge scope size failed");
  ss << tmp;
  ss << std::endl;
  GE_CHK_STATUS_RET(this->LocalTBufAlloc(tmp), "Codegen alloc local tbuf failed");
  ss << tmp;
  GE_CHK_STATUS_RET(this->LocalTQueAlloc(tmp), "Codegen alloc local tque failed");
  ss << tmp;

  result = ss.str();
  return ge::SUCCESS;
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

std::string TPipe::SyncMte2ToMte3(const Tensor in_tensor) const {
  stringstream ss;
  std::string event_name = in_tensor.Str() + "_e";
  std::string sync_name = in_tensor.Str() + "_s";

  ss << "auto " << event_name << " = tpipe.AllocEventID<HardEvent::MTE2_MTE3>();" << std::endl
     << "TQueSync<PIPE_MTE2, PIPE_MTE3> " << sync_name << ";" << std::endl
     << sync_name << ".SetFlag(" << event_name << ");" << std::endl
     << sync_name << ".WaitFlag(" << event_name << ");" << std::endl
     << "tpipe.ReleaseEventID<HardEvent::MTE2_MTE3>(" << event_name << ");" << std::endl;
  return ss.str();
}

void TPipe::ParseQueBindings(const ascir::ImplGraph &graph) {
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Load>(node) || IsOps<Gather>(node)) {
      std::set<std::string> peer_node_types;
      for (const auto &out_data_node : node->GetOutDataNodes()) {
        peer_node_types.emplace(out_data_node->GetType());
      }
      const auto node_que_id = node->outputs[0].attr.que.id;
      if ((peer_node_types.size() == 1U) && IsOps<Store>(node->GetOutDataNodes().at(0U))) {
        GELOGI("Load node: %s connected to Store, output qid = %ld", node->GetName().c_str(), node_que_id);
        load_store_qids.emplace(node_que_id);
      } else {
        non_load_store_qids.insert(node_que_id);
      }
    }
  }
}

Status LoopAxisDistance(const std::vector<ascir::AxisId> &current_loop,
                        const std::vector<ascir::AxisId> &node_sched_axis, const ascir::AxisId node_loop_axis,
                        int32_t &distance) {
  if (node_sched_axis.size() == 0 || node_loop_axis == ge::kIdNone) {
    distance = current_loop.size();
    return ge::SUCCESS;
  }

  int same_axis_num = 0;
  for (size_t i = 0; i < node_sched_axis.size() && i < current_loop.size(); ++i) {
    if (node_sched_axis[i] == current_loop[i]) {
      same_axis_num++;
    } else if (node_sched_axis[i] == node_loop_axis) {
      break;
    }
  }

  int loop_axis_pos = -1;
  for (size_t i = 0; i < node_sched_axis.size(); ++i) {
    if (node_loop_axis == node_sched_axis[i]) {
      loop_axis_pos = i;
      break;
    }
  }

  if (loop_axis_pos < 0) {
    GELOGE(ge::FAILED, "Codegen node loop axis not found in node_sched_axis");
    return ge::FAILED;
  }

  if (same_axis_num < current_loop.size()) {
    if (loop_axis_pos < same_axis_num) {
      distance = -(current_loop.size() - loop_axis_pos);
      return ge::SUCCESS;
    } else {
      distance = -(current_loop.size() - same_axis_num);
      return ge::SUCCESS;
    }
  } else {
    distance = (loop_axis_pos + 1) - current_loop.size();
    return ge::SUCCESS;
  }

  return ge::SUCCESS;
}

ApiTensor::ApiTensor()
    : id(ge::kIdNone),
      reuse_id(ge::kIdNone),
      reuse_from(nullptr),
      reuse_next(nullptr),
      share_prev(nullptr),
      share_next(nullptr),
      write(nullptr) {}

Status ApiCall::Init(const ascir::NodeView &node) {
  this->unit = node->attr.api.unit;
  this->type = node->GetType();
  if (!IsOps<Output>(node)) {
    for (auto o : node->outputs()) {
      auto &t = this->outputs.emplace_back();
      t.id = o->attr.mem.tensor_id;
      t.reuse_id = o->attr.mem.reuse_id;
      t.write = this;
    }
  }
  GE_CHK_STATUS_RET(ParseAttr(node));
  return ge::SUCCESS;
}

Status ApiCall::ParseAttr(const ascir::NodeView &node) {
  return ge::SUCCESS;
}

static Status NopApicall(std::string func, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                         std::string &result) {
  (void)func;
  (void)tpipe;
  (void)current_axis;
  (void)inputs;
  (void)outputs;
  (void)api_attr;
  result = "";
  return ge::SUCCESS;
}

static void SaveApiLoopAxisParams(const VectorizedAixsLoopMergeStatus &merge_info, ApiLoopParams &param) {
  if (merge_info.merge_repeats.size() == 1) {
    param.cal_count = merge_info.merge_repeats[0];
  } else if (merge_info.merge_repeats.size() > 1) {
    int64_t total_len = merge_info.merge_repeats.size();
    param.cal_count = merge_info.merge_repeats[total_len - 1];
    param.input_second_to_last_stride = merge_info.inputs_strides[0][total_len - 2];
    param.output_second_to_last_stride = merge_info.outputs_strides[0][total_len - 2];

    param.outer_repeats.assign(merge_info.merge_repeats_str.begin(), merge_info.merge_repeats_str.end() - 1);
    for (size_t i = 0; i < param.inputs_strides.size(); i++) {
      param.inputs_strides[i].assign(merge_info.inputs_strides[i].begin(), merge_info.inputs_strides[i].end() - 1);
    }

    for (size_t i = 0; i < param.outputs_strides.size(); i++) {
      param.outputs_strides[i].assign(merge_info.outputs_strides[i].begin(), merge_info.outputs_strides[i].end() - 1);
    }
  }
}

static void GetOneAxisSize(const TPipe &tpipe, const Tensor &tensor, const uint32_t idx, std::stringstream &ss) {
  auto axis_pos = tensor.vectorized_axis_pos[idx];
  ascir::AxisId axis_id = tensor.axis[axis_pos];
  if (tpipe.tiler.GetAxis(axis_id).type != ascir::Axis::Type::kAxisTypeTileInner ||
      tensor.vectorized_axis[0] == axis_id) {
    ss << tpipe.tiler.ActualSize(tensor.axis_size[axis_pos]);
    return;
  }
  ss << tpipe.tiler.Size(tensor.axis_size[axis_pos]);
}

static void SaveApiLoopAxisStatus(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs,
                                  int64_t vec_cur_idx, VectorizedAixsLoopStatus &axis_info,
                                  VectorizedAixsLoopMergeStatus &merge_info, const TPipe &tpipe) {
  stringstream ss;
  auto axis_pos = inputs[0].vectorized_axis_pos[vec_cur_idx];
  GetOneAxisSize(tpipe, inputs[0], vec_cur_idx, ss);
  merge_info.merge_repeats_str.emplace_back(ss.str());
  merge_info.merge_repeats.emplace_back(inputs[0].axis_size[axis_pos]);

  for (size_t i = 0; i < inputs.size(); i++) {
    merge_info.inputs_strides[i].emplace_back(inputs[i].vectorized_strides[vec_cur_idx]);
    axis_info.prev_input_axis_stride[i] = inputs[i].vectorized_strides[vec_cur_idx];
  }

  for (size_t i = 0; i < outputs.size(); i++) {
    merge_info.outputs_strides[i].emplace_back(outputs[i].vectorized_strides[vec_cur_idx]);
    axis_info.prev_output_axis_stride[i] = outputs[i].vectorized_strides[vec_cur_idx];
  }
  axis_info.prev_repeat = inputs[0].axis_size[axis_pos];
}

static bool CheckAxisContinuous(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs,
                                VectorizedAixsLoopStatus &axis_info, int64_t index) {
  for (size_t i = 0; i < inputs.size(); i++) {
    ascir::SizeExpr cur_axis_stride = axis_info.prev_input_axis_stride[i] * axis_info.prev_repeat;
    if (cur_axis_stride != inputs[i].vectorized_strides[index]) {
      return false;
    }
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    ascir::SizeExpr cur_axis_stride = axis_info.prev_output_axis_stride[i] * axis_info.prev_repeat;
    if (cur_axis_stride != outputs[i].vectorized_strides[index]) {
      return false;
    }
  }
  return true;
}
static bool GenerateApiLoopParams(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs,
                                  ApiLoopParams &param, const TPipe &tpipe) {
  param.inputs_strides.resize(inputs.size());
  param.outputs_strides.resize(outputs.size());
  VectorizedAixsLoopStatus axis_info;
  for (size_t i = 0; i < inputs.size(); i++) {
    axis_info.prev_input_axis_stride.push_back(ge::ops::One);
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    axis_info.prev_output_axis_stride.push_back(ge::ops::One);
  }
  VectorizedAixsLoopMergeStatus merge_info;
  merge_info.inputs_strides.resize(inputs.size());
  merge_info.outputs_strides.resize(outputs.size());

  int64_t vec_cur_idx = inputs[0].vectorized_axis.size() - 1;
  bool has_non_zero_axis = false;
  while (vec_cur_idx >= 0) {
    bool ignore_zero_axis = has_non_zero_axis || vec_cur_idx == 0 ||
                            inputs[0].vectorized_strides[vec_cur_idx - 1] == One ||
                            inputs[0].vectorized_strides[vec_cur_idx - 1] == Zero;
    if (inputs[0].vectorized_strides[vec_cur_idx] == Zero && ignore_zero_axis) {
      vec_cur_idx--;
      continue;
    }
    has_non_zero_axis = true;
    if (!CheckAxisContinuous(inputs, outputs, axis_info, vec_cur_idx)) {
      SaveApiLoopAxisStatus(inputs, outputs, vec_cur_idx, axis_info, merge_info, tpipe);
      vec_cur_idx--;
      continue;
    }

    if (merge_info.merge_repeats.empty()) {
      SaveApiLoopAxisStatus(inputs, outputs, vec_cur_idx, axis_info, merge_info, tpipe);
      vec_cur_idx--;
      continue;
    }

    std::string product_str;
    stringstream ss;
    auto axis_pos = inputs[0].vectorized_axis_pos[vec_cur_idx];
    GetOneAxisSize(tpipe, inputs[0], vec_cur_idx, ss);
    product_str = ss.str() + " * " + merge_info.merge_repeats_str.back();
    merge_info.merge_repeats_str.pop_back();
    merge_info.merge_repeats_str.push_back(product_str);

    ascir::SizeExpr product = inputs[0].axis_size[axis_pos] * merge_info.merge_repeats.back();
    axis_info.prev_repeat = product;
    merge_info.merge_repeats.pop_back();
    merge_info.merge_repeats.push_back(product);

    for (size_t i = 0; i < inputs.size(); i++) {
      axis_info.prev_input_axis_stride[i] = inputs[i].vectorized_strides[vec_cur_idx];
    }

    for (size_t i = 0; i < outputs.size(); i++) {
      axis_info.prev_output_axis_stride[i] = outputs[i].vectorized_strides[vec_cur_idx];
    }
    axis_info.prev_repeat = inputs[0].axis_size[axis_pos];
    vec_cur_idx--;
  }
  std::reverse(merge_info.merge_repeats.begin(), merge_info.merge_repeats.end());
  std::reverse(merge_info.merge_repeats_str.begin(), merge_info.merge_repeats_str.end());
  for (size_t i = 0; i < merge_info.inputs_strides.size(); i++) {
    std::reverse(merge_info.inputs_strides[i].begin(), merge_info.inputs_strides[i].end());
  }

  for (size_t i = 0; i < merge_info.outputs_strides.size(); i++) {
    std::reverse(merge_info.outputs_strides[i].begin(), merge_info.outputs_strides[i].end());
  }
  SaveApiLoopAxisParams(merge_info, param);
  return true;
}

static std::string CalcInnerOffset(const TPipe &tpipe, const std::vector<ascir::SizeExpr> &strides) {
  std::stringstream ss;
  for (size_t i = 0; i < strides.size(); i++) {
    ss << "outer_for_" << i << " * " << tpipe.tiler.Size(strides[i]);
    if (i != strides.size() - 1) {
      ss << " + ";
    }
  }
  return ss.str();
}

void CreateOuterFor(const TPipe &tpipe, const std::vector<ascir::SizeExpr> &outer_repeats, const std::stringstream &ss1,
                    std::stringstream &ss, size_t cur_idx) {
  if (cur_idx == outer_repeats.size()) {
    return;
  }
  ss << "for( int outer_for_" << cur_idx << " = 0; outer_for_" << cur_idx << " < "
     << tpipe.tiler.ActualSize(outer_repeats[cur_idx]) << "; outer_for_" << cur_idx << "++) {" << std::endl;
  CreateOuterFor(tpipe, outer_repeats, ss1, ss, cur_idx + 1);
  if (cur_idx == outer_repeats.size() - 1) {
    ss << ss1.str() << std::endl;
  }
  ss << "}" << std::endl;
}

static void CreateComputeNodeOuterFor(const TPipe &tpipe, const std::vector<std::string> &outer_repeats,
                                      const std::stringstream &ss1, std::stringstream &ss, size_t cur_idx) {
  if (cur_idx == outer_repeats.size()) {
    return;
  }
  ss << "for( int outer_for_" << cur_idx << " = 0; outer_for_" << cur_idx << " < " << outer_repeats[cur_idx]
     << "; outer_for_" << cur_idx << "++) {" << std::endl;
  CreateComputeNodeOuterFor(tpipe, outer_repeats, ss1, ss, cur_idx + 1);
  if (cur_idx == outer_repeats.size() - 1) {
    ss << ss1.str() << std::endl;
  }
  ss << "}" << std::endl;
}

static bool EnableCastMaskModeOptimize(const std::string &input_dtype, const std::string &output_dtype) {
  std::vector<std::pair<std::string, std::string>> src_cast_dst_lists = {
      // first is input dtype, second is output dtype
      {"uint8_t", "half"},  {"int64_t", "float"},   {"int64_t", "int32_t"}, {"half", "float"},
      {"half", "int32_t"},  {"half", "int16_t"},    {"half", "int8_t"},     {"half", "uint8_t"},
      {"half", "int4_t"},   {"float", "half"},      {"float", "int64_t"},   {"float", "int32_t"},
      {"float", "int16_t"}, {"float", "bfloat16"},  {"int4_t", "half"},     {"int16_t", "half"},
      {"int16_t", "float"}, {"int32_t", "float"},   {"int32_t", "int64_t"}, {"int32_t", "int16_t"},
      {"int32_t", "half"},  {"bfloat16", "int32_t"}};
  std::pair<std::string, std::string> src_cast_dst = {input_dtype, output_dtype};
  GELOGD("current cast from %s to %s", input_dtype.c_str(), output_dtype.c_str());
  return std::find(src_cast_dst_lists.begin(), src_cast_dst_lists.end(), src_cast_dst) != src_cast_dst_lists.end();
}

static bool GetMaxDtypeSize(const ge::DataType input_data_type, const ge::DataType out_put_data_type,
                            std::string &dtype_size) {
  const int32_t input_dtype_size = GetSizeByDataType(input_data_type);
  GE_CHK_BOOL_RET_STATUS_NOLOG(input_dtype_size > 0, false);
  const int32_t output_dtype_size = GetSizeByDataType(out_put_data_type);
  GE_CHK_BOOL_RET_STATUS_NOLOG(output_dtype_size > 0, false);
  int32_t max_dtype_size;
  // DT_INT4类型的dtype size会超过kDataTypeSizeBitOffset，当DT_INT4与其他类型之间的转换时，取与它进行转换的dtype size
  if (input_dtype_size >= ge::kDataTypeSizeBitOffset || output_dtype_size >= ge::kDataTypeSizeBitOffset) {
    max_dtype_size = input_dtype_size >= ge::kDataTypeSizeBitOffset ? output_dtype_size : input_dtype_size;
  } else {
    max_dtype_size = std::max(input_dtype_size, output_dtype_size);
  }
  dtype_size = std::to_string(max_dtype_size);
  return true;
}

Status CastApicall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                   const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                   const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                   std::string &result) {
  (void)unaryname;
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  GELOGI("cast x_dtype:%d, y.dtype:%d.", static_cast<int32_t>(x.dtype), static_cast<int32_t>(y.dtype));
  GE_ASSERT_TRUE((x.dtype != y.dtype), "cast s_dtype:%d, y.dtype:%d", static_cast<int32_t>(x.dtype),
                 static_cast<int32_t>(y.dtype));
  // 通过 src_dtype 和 dst_dtype 获取 mode
  std::string x_dtype;
  std::string y_dtype;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x.dtype, x_dtype), "get name of dtype:%d failed", static_cast<int32_t>(x.dtype));
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, y_dtype), "get name of dtype:%d failed", static_cast<int32_t>(y.dtype));
  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x);
  ub_outputs.push_back(y);
  bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
  GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
  stringstream ss;
  size_t outer_repeats_size = param.outer_repeats.size();
  if (outer_repeats_size == 0) {
    GELOGD("outer_repeats_size is 0, x_dtype = %s, y_dtype = %s", x_dtype.c_str(), y_dtype.c_str());
    ss << "CastExtend(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << x.actual_size << ", " << tpipe.tmp_buf << ");"
       << std::endl;
  } else {
    if (EnableCastMaskModeOptimize(x_dtype, y_dtype)) {
      GELOGD("enable cast mask mode optimize, x_dtype = %s, y_dtype = %s", x_dtype.c_str(), y_dtype.c_str());
      // 获取输入输出中最大的数据类型max_dtype_size
      std::string dtype_size;
      GE_CHK_BOOL_RET_STATUS(GetMaxDtypeSize(x.dtype, y.dtype, dtype_size) == true, ge::FAILED,
                             "get max data type size failed, x_dtype = %s, y_dtype = %s", x_dtype.c_str(),
                             y_dtype.c_str());
      size_t input_strides_size = param.inputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_input_strides(param.inputs_strides[0].begin(),
                                                       param.inputs_strides[0].begin() + input_strides_size - 1);
      std::string input_inner_offset = input_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_input_strides);

      size_t output_strides_size = param.outputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                        param.outputs_strides[0].begin() + output_strides_size - 1);
      std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);

      std::stringstream ss1;
      ss1 << "CastExtend(" << y << "[" << output_inner_offset << "], " << x << "[" << input_inner_offset << "], "
          << param.outer_repeats[outer_repeats_size - 1] << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.output_second_to_last_stride) << ", " << dtype_size << ", " << tpipe.tmp_buf << ");"
          << std::endl;
      if (outer_repeats_size == 1) {
        ss << ss1.str();
      } else {
        std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                     param.outer_repeats.begin() + outer_repeats_size - 1);
        CreateComputeNodeOuterFor(tpipe, inner_outer_repeats, ss1, ss, 0);
      }
    } else {
      GELOGD("not enable cast mask mode optimize, x_dtype = %s, y_dtype = %s", x_dtype.c_str(), y_dtype.c_str());
      std::string input_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
      std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
      std::stringstream ss1;
      ss1 << "CastExtend(" << y << "[" << output_inner_offset << "], " << x << "[" << input_inner_offset << "], "
          << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf << ");" << std::endl;
      CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
    }
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status UnaryApicall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                    const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                    std::string &result) {
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(x.dtype, blk_align), "Codegen blk align failed");
  ss << unaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << blk_align << "(" << x.actual_size << "));"
     << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

static Status UnaryApicallNeedTmpbufAndDtypeWidthChanged(
    std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
    const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr, std::string &result) {
  (void)unaryname;
  (void)api_attr;

  auto x = inputs[0].get();
  auto y = outputs[0].get();
  GE_ASSERT_TRUE((x.dtype != y.dtype), "cast s_dtype:%d, y.dtype:%d", static_cast<int32_t>(x.dtype),
                 static_cast<int32_t>(y.dtype));

  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x);
  ub_outputs.push_back(y);
  bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
  GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
  stringstream ss;
  if (param.outer_repeats.size() == 0) {
    ss << unaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << x.actual_size << " ," << tpipe.tmp_buf << ");"
       << std::endl;
  } else {
    std::string input_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
    std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
    std::stringstream ss1;
    ss1 << unaryname << "(" << y << "[" << output_inner_offset << "], " << x << "[" << input_inner_offset << "], "
        << tpipe.tiler.ActualSize(param.cal_count) << " ," << tpipe.tmp_buf << ");" << std::endl;
    CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status UnaryApiTmpCall(std::string unaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                       const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                       const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                       std::string &result) {
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  ss << unaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << x.actual_size << "," << tpipe.tmp_buf << ");"
     << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status NegApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                  std::string &result) {
  (void)binaryname;
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x.dtype));
  ss << "Muls(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
     << "(" << dtype_name << ")(-1), " << x.actual_size << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status WhereApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                    const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                    std::string &result) {
  (void)api_attr;
  size_t x1_idx = 0;
  size_t x2_idx = 1;
  size_t x3_idx = 2;
  auto x1 = inputs[x1_idx].get();
  auto x2 = inputs[x2_idx].get();
  auto x3 = inputs[x3_idx].get();
  auto y = outputs[0].get();

  GELOGD("x2, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x2.is_constant), static_cast<int32_t>(x2.is_ub_scalar),
         static_cast<int32_t>(x2.need_gen_get_value_of_ub_scalar));
  GELOGD("x3, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x3.is_constant), static_cast<int32_t>(x3.is_ub_scalar),
         static_cast<int32_t>(x3.need_gen_get_value_of_ub_scalar));

  // todo 暂不支持非标量且需要广播的场景
  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x1);
  if (!x2.is_constant && !x2.need_gen_get_value_of_ub_scalar) {
    ub_inputs.push_back(x2);
  }
  if (!x3.is_constant && !x3.need_gen_get_value_of_ub_scalar) {
    ub_inputs.push_back(x3);
  }
  ub_outputs.push_back(y);
  bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
  GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
  stringstream ss;

  const bool x2_is_scalar_scene = (x2.is_constant) || (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar);
  const bool x3_is_scalar_scene = (x3.is_constant) || (x3.is_ub_scalar && x3.need_gen_get_value_of_ub_scalar);
  // api层面x2 x2 dtype类型一样
  std::string x2_dtype_name;
  std::string x3_dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, x2_dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x2.dtype));
  GE_CHK_STATUS_RET(Tensor::DtypeName(x3.dtype, x3_dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x3.dtype));
  GE_ASSERT_TRUE(x2_dtype_name == x3_dtype_name, "x2_dtype_name:%s, x3_dtype_name:%s", x2_dtype_name.c_str(),
                 x3_dtype_name.c_str());
  std::string x2_scalar =
      x2.need_gen_get_value_of_ub_scalar ? ("(" + x2_dtype_name + ")" + x2.ub_scalar_name) : x2.Str();
  std::string x3_scalar =
      x3.need_gen_get_value_of_ub_scalar ? ("(" + x3_dtype_name + ")" + x3.ub_scalar_name) : x3.Str();
  if (param.outer_repeats.size() == 0) {
    ss << binaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "  // 输出
       << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], ";                    // 输入1
    if (x2_is_scalar_scene) {
      ss << x2_scalar << ", ";  // 输入2
    } else {
      ss << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], ";  // 输入2
    }
    if (x3_is_scalar_scene) {
      ss << x3_scalar << ", ";  // 输入3
    } else {
      ss << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "], ";  // 输入3
    }
    ss << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
  } else {
    std::stringstream ss1;
    uint32_t index = 0U;
    std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
    std::string x1_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
    ss1 << binaryname << "(" << y << "[" << output_inner_offset << "], "  // 输出
        << x1 << "[" << x1_inner_offset << "], ";                         // 输入1
    if (x2_is_scalar_scene) {
      ss1 << x2_scalar << ", ";  // 输入2
    } else {
      index++;
      std::string x2_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[index]);
      ss1 << x2 << "[" << x2_inner_offset << "], ";  // 输入2
    }
    if (x3_is_scalar_scene) {
      ss1 << x3_scalar << ", ";  // 输入3
    } else {
      index++;
      std::string x3_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[index]);
      ss1 << x3 << "[" << x3_inner_offset << "], ";  // 输入3
    }
    ss1 << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf << ");" << std::endl;
    CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
  }

  result = ss.str();
  return ge::SUCCESS;
}

static bool EnableCompareMaskModeOptimize(const std::string &input_dtype, const std::string &compare_mode) {
  std::set<std::string> candidates = {"float", "half", "int32_t"};
  std::set<std::string> dtype_supports = {"EQ", "NE", "GT", "LE", "GE"};
  return candidates.count(input_dtype) || (input_dtype == "int64_t" && dtype_supports.count(compare_mode));
}

Status CompareApicall(std::string compare_mode, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                      const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                      const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                      std::string &result) {
  (void)api_attr;
  auto x1 = inputs[0].get();
  auto x2 = inputs[1].get();
  auto y = outputs[0].get();
  stringstream ss;
  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;

  // 如果第2个输入是ub_scalar场景, 初始化x2为ub_scalar对应的变量
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x2.dtype));
  std::string x2_scalar = x2.Str();
  if (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar) {
    x2_scalar = "(" + dtype_name + ")" + x2.ub_scalar_name;
  }

  bool is_scalar_scene = (x2.is_constant) || (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar);
  if (is_scalar_scene) {
    ub_inputs.push_back(x1);
    ub_outputs.push_back(y);
    bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
    GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
    if (param.outer_repeats.size() == 0) {
      ss << "CompareScalarExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2_scalar << ", "
         << "CMPMODE::" << compare_mode << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    } else {
      std::string input_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
      std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
      std::stringstream ss1;
      ss1 << "CompareScalarExtend" << "(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input_inner_offset
          << "], " << x2_scalar << ", "
          << "CMPMODE::" << compare_mode << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf
          << ");" << std::endl;
      CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
    }
  } else {
    ub_inputs.push_back(x1);
    ub_inputs.push_back(x2);
    ub_outputs.push_back(y);
    bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
    GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
    size_t outer_repeats_size = param.outer_repeats.size();
    if (outer_repeats_size == 0) {
      ss << "CompareExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
         << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2 << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
         << "CMPMODE::" << compare_mode << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    } else {
      if (EnableCompareMaskModeOptimize(dtype_name, compare_mode)) {
        // 目前只会对float32和float16相互转换的case做mask模式下的性能优化
        size_t input0_strides_size = param.inputs_strides[0].size();
        std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[0].begin(),
                                                          param.inputs_strides[0].begin() + input0_strides_size - 1);
        std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

        size_t input1_strides_size = param.inputs_strides[1].size();
        std::vector<ascir::SizeExpr> inner1_input_strides(param.inputs_strides[1].begin(),
                                                          param.inputs_strides[1].begin() + input1_strides_size - 1);
        std::string input1_inner_offset = input1_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner1_input_strides);

        size_t output_strides_size = param.outputs_strides[0].size();
        std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                          param.outputs_strides[0].begin() + output_strides_size - 1);
        std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);

        std::string dtype_size = "4";
        std::stringstream ss1;
        ss1 << "CompareExtend<" << dtype_name << ", CMPMODE::" << compare_mode << ">(" << y << "["
            << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], " << x2 << "["
            << input1_inner_offset << "], " << param.outer_repeats[outer_repeats_size - 1] << ", "
            << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tiler.Size(param.input_second_to_last_stride)
            << ", " << tpipe.tiler.Size(param.output_second_to_last_stride) << ", " << tpipe.tmp_buf << ");"
            << std::endl;
        if (outer_repeats_size == 1) {
          ss << ss1.str();
        } else {
          std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                       param.outer_repeats.begin() + outer_repeats_size - 1);
          CreateComputeNodeOuterFor(tpipe, inner_outer_repeats, ss1, ss, 0);
        }
      } else {
        std::string x1_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
        std::string x2_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[1]);
        std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
        std::stringstream ss1;
        ss1 << "CompareExtend" << "(" << y << "[" << output_inner_offset << "], " << x1 << "[" << x1_inner_offset
            << "], " << x2 << "[" << x2_inner_offset << "], "
            << "CMPMODE::" << compare_mode << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf
            << ");" << std::endl;
        CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
      }
    }
  }

  result = ss.str();
  return ge::SUCCESS;
}

static void GetReduceMergedSize(const TPipe &tpipe, std::stringstream &ss, const Tensor &src, const Tensor &dst,
                                bool is_tail = false) {
  std::stringstream first, first_actual, last, last_actual;
  first << "{uint32_t " << (is_tail ? "first_tail" : "first") << " = ";
  first_actual << "uint32_t " << (is_tail ? "first_tail_actual" : "first_actual") << " = ";
  last << "uint32_t " << (is_tail ? "last_tail" : "last") << " = ";
  last_actual << "uint32_t " << (is_tail ? "last_tail_actual" : "last_actual") << " = ";
  std::string dtype_name;
  Tensor::DtypeName(dst.dtype, dtype_name);
  bool is_last = false;
  bool is_first = true;
  const size_t num_axes = src.vectorized_axis.size();
  ascir::SizeExpr lastNonZeroStride = Zero;
  for (size_t i = 0; i < num_axes; ++i) {
    const auto axis = tpipe.tiler.GetAxis(src.vectorized_axis[i]);
    const auto axis_size = tpipe.tiler.AxisSize(src.vectorized_axis[i]);
    if (!is_last && i > 0) {
      is_last = (dst.vectorized_strides[i] == 0 && dst.vectorized_strides[i - 1] != 0) ||
                (dst.vectorized_strides[i] != 0 && dst.vectorized_strides[i - 1] == 0);
    }
    if (i == num_axes - 1) {
      if (is_first) {
        first << ";\n";
        first_actual << ";\n";
        last << KernelUtils::SizeAlign() << "(" << axis_size << ", 32/sizeof(" << dtype_name << "))";
        last_actual << KernelUtils::SizeAlign() << "(" << axis.actual_size << ", 32/sizeof(" << dtype_name << "))";
      } else {
        last << " * " << tpipe.tiler.Size(lastNonZeroStride);
        last_actual << " * " << tpipe.tiler.Size(lastNonZeroStride);
      }
      continue;
    }
    if (is_last) {
      if (src.vectorized_strides[i] != Zero) {
        lastNonZeroStride = src.vectorized_strides[i];
      }
      if (is_first) {
        first << ";\n";
        first_actual << ";\n";
        last << axis_size;
        last_actual << axis.actual_size;
        is_first = false;
      } else {
        last << " * " << axis_size;
        last_actual << " * " << axis.actual_size;
      }
      continue;
    }
    if (i == 0) {
      first << axis_size;
      first_actual << axis.actual_size;
    } else {
      first << " * " << axis_size;
      first_actual << " * " << axis.actual_size;
    }
  }
  ss << first.str() << first_actual.str() << last.str() << ";\n" << last_actual.str() << ";\n";
  return;
}

static bool isTilerLastReduceAxis(const Tensor &tensor) {
  int count = 0;
  for (auto stride : tensor.vectorized_strides) {
    if (stride == 0) {
      count++;
    }
  }
  return count == 1;
}

static bool IsNeedMultiReduce(const Tiler &tiler, const Tensor &tensor, ascir::AxisId axis_id) {
  int64_t total_count = 0;
  int64_t valid_count = 0;
  std::function<void(ascir::AxisId)> recursive_functor = [&](ascir::AxisId id) {
    Axis axis = tiler.GetAxis(id);
    auto pos = std::find(tensor.axis.begin(), tensor.axis.end(), id);
    if (pos != tensor.axis.end()) {
      size_t diff = pos - tensor.axis.begin();
      total_count++;
      valid_count = tensor.axis_strides[diff] == Zero ? valid_count + 1 : valid_count;
      return;
    }
    for (size_t i = 0; i < axis.from.size(); i++) {
      auto from_axis = tiler.GetAxis(axis.from[i]);
      bool need_recursive = from_axis.type != Axis::Type::kAxisTypeOriginal;
      auto pos = std::find(tensor.axis.begin(), tensor.axis.end(), axis.from[i]);
      if (pos != tensor.axis.end()) {
        size_t diff = pos - tensor.axis.begin();
        total_count++;
        valid_count = tensor.axis_strides[diff] == Zero ? valid_count + 1 : valid_count;
        return;
      }
      if (need_recursive) {
        for (size_t j = 0; j < from_axis.from.size(); j++) {
          recursive_functor(from_axis.from[j]);
        }
      }
    }
  };
  recursive_functor(axis_id);
  return total_count == valid_count;
}

static void reduce_mean_generate(std::string &dtype_name, const TPipe &tpipe, const Tensor &dst,
                                 std::string &reduce_dim_a, std::stringstream &ss) {
  std::set<ascir::AxisId> r_from_axis;
  for (size_t i = 0; i < dst.axis_strides.size(); i++) {
    if (dst.axis_strides[i] == 0) {  // 如果目标张量的轴步长为0
      auto axis_id = dst.axis[i];  // 获取当前轴ID
      // 定义递归函数用于收集原始轴
      std::function<void(int)> collect_original_axes = [&](int current_axis_id) {
        auto axis = tpipe.tiler.GetAxis(current_axis_id);  // 获取当前轴对象
        if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
          r_from_axis.insert(current_axis_id);  // 如果是原始轴则加入集合
        } else {
          // 否则递归处理所有来源轴
          for (auto from_axis_id : axis.from) {
            collect_original_axes(from_axis_id);
          }
        }
      };
      collect_original_axes(axis_id);  // 从当前轴开始递归收集
    }
  }
  ss << "const float dimr_recip = 1.0f / (";
  uint32_t count = 0;
  for (auto axis_id : r_from_axis) {
    if (count == 0) {
      ss << tpipe.tiler.AxisSize(axis_id);
      count++;
    } else {
      ss << " * " << tpipe.tiler.AxisSize(axis_id);
    }
  }
  ss << ");" << std::endl;
  ss << "Muls(" << dst << ", " << dst << ", " << "dimr_recip, "
    << KernelUtils::SizeAlign() << "(" << reduce_dim_a << ", 32 / sizeof(" << dtype_name << ")));" << std::endl;
  return;
}

Status NonDichotomyReduceApicall(std::string api_name, const TPipe &tpipe,
                                 const std::vector<ascir::AxisId> &current_axis,
                                 const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                 const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                 const ApiAttr &api_attr, std::string &result) {
  (void)api_attr;
  std::map<std::string, std::pair<int, std::string>> reduce_mapping = {
      {"Min", {ReduceOpType::kMin, "Min"}},  {"Max", {ReduceOpType::kMax, "Max"}},
      {"Any", {ReduceOpType::kAny, "Max"}},  {"All", {ReduceOpType::kAll, "Min"}},
      {"Sum", {ReduceOpType::kSum, "Add"}},  {"Prod", {ReduceOpType::kProd, "Mul"}},
      {"Mean", {ReduceOpType::kMean, "Add"}}};
  auto iter = reduce_mapping.find(api_name);
  GE_CHK_BOOL_RET_STATUS(iter != reduce_mapping.end(), ge::FAILED, "Codegen unsupported reduce api::%s",
                         api_name.c_str());
  auto &[type_value, instr_type] = iter->second;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  x.isAr = (y.vectorized_strides.back() == 0);
  std::unordered_map<bool, std::string> reduce_pattern_map = {{true, "AscendC::Pattern::Reduce::AR"},
                                                              {false, "AscendC::Pattern::Reduce::RA"}};
  std::string reduce_pattern = reduce_pattern_map[x.isAr];
  stringstream ss;
  GetReduceMergedSize(tpipe, ss, x, y);
  bool is_last_axis = isTilerLastReduceAxis(y);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(y.dtype));
  GELOGI("Tensor::DtypeName(y.dtype) == %s", dtype_name.c_str());
  std::string reduce_dim_a = "reduce_dim_a";
  if (x.isAr) {
    if (api_name == "Mean") {
      ss << reduce_dim_a << " = first_actual;" << std::endl;
    }
    std::string is_last_axis_str = is_last_axis ? "true" : "false";
    ss << "ReduceInit<" << dtype_name << ", " << type_value << ", " << is_last_axis_str << ">(" << x << ", "
       << "first_actual"
       << ", last" << ", last_actual, " << tpipe.tiler.GetAxis(x.vectorized_axis.back()).actual_size << ");"
       << std::endl;
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  } else {
    if (api_name == "Mean") {
      ss << reduce_dim_a << " = last_actual;" << std::endl;
    }
  }
  ss << "uint32_t tmp_reduce_shape[] = {first_actual, last};" << std::endl;
  bool need_multi_reduce = IsNeedMultiReduce(tpipe.tiler, y, current_axis.back());
  if (!need_multi_reduce) {
    std::string new_api_name = api_name == "Mean" ? "Sum" : api_name;
    if (new_api_name == "Sum" && dtype_name == "int32_t") {
      ss << "ReduceSumInt32<" << dtype_name << ", " << reduce_pattern << ", false>"
          << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "],"
          << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x)
          << "], " << tpipe.tmp_buf <<",tmp_reduce_shape, true);" << std::endl;
    } else {
      ss << "Reduce" << new_api_name << "<" << dtype_name << ", " << reduce_pattern << ", false>"
          << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "],"
          << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x)
          << "], " << tpipe.tmp_buf <<",tmp_reduce_shape, true);" << std::endl;
    }
    if (api_name == "Mean") {
      reduce_mean_generate(dtype_name, tpipe, y, reduce_dim_a, ss);
    }
    ss << "}" << std::endl;
  } else {
    ss << "LocalTensor<" << dtype_name << "> tmp_reduce;" << std::endl;
    ss << "tmp_reduce = " << tpipe.tmp_buf << "_0" << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
    api_name = api_name == "Mean" ? "Sum" : api_name;
    if (api_name == "Sum" && dtype_name == "int32_t") {
      ss << "ReduceSumInt32<" << dtype_name << ", " << reduce_pattern << ", false>"
         << "(tmp_reduce[0], " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << tpipe.tmp_buf << ",tmp_reduce_shape, true);" << std::endl;
    } else {
      ss << "Reduce" << api_name << "<" << dtype_name << "," << reduce_pattern << ", false>"
         << "(tmp_reduce[0], " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << tpipe.tmp_buf << ",tmp_reduce_shape, true);" << std::endl;
    }
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    ss << "uint32_t temp_size = " << KernelUtils::SizeAlign() << "(" << y.actual_size << ", 32/sizeof(" << dtype_name
       << "));" << std::endl;
    ss << "if (" << tpipe.tiler.GetAxis(current_axis.back()) << " == 0) {" << std::endl;
    ss << "DataCopyExtend(" << y << "[0], " << "tmp_reduce[0], " << "temp_size);" << std::endl;
    ss << "} else {" << std::endl;
    ss << "AscendC::" << instr_type << "(" << y << "[0], " << "tmp_reduce[0], " << y << "[0], temp_size);\n"
       << "}" << std::endl;
    ss << "}" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

static void SetDataCopyParams(const std::vector<ascir::SizeExpr> &merge_repeats,
                              const std::vector<ascir::SizeExpr> &merge_gm_strides,
                              const std::vector<ascir::SizeExpr> &merge_ub_strides, DataCopyParams &param) {
  param.repeats.assign(merge_repeats.begin(), merge_repeats.end());
  param.gm_strides.assign(merge_gm_strides.begin(), merge_gm_strides.end());
  param.ub_strides.assign(merge_ub_strides.begin(), merge_ub_strides.end());
}

static void UpdateCalculatedDmaStatus(const Tensor &gm_tensor, const Tensor &ub_tensor, int64_t idx,
                                      int64_t vec_cur_idx, AxisInfo &axis_info, MergeInfo &merge_info) {
  merge_info.merge_repeats.emplace_back(gm_tensor.axis_size[idx]);
  merge_info.merge_gm_strides.emplace_back(gm_tensor.axis_strides[idx]);
  merge_info.merge_ub_strides.emplace_back(ub_tensor.vectorized_strides[vec_cur_idx]);
  axis_info.prev_axis_stride = gm_tensor.axis_strides[idx];
  axis_info.prev_vectorized_axis_stride = ub_tensor.vectorized_strides[vec_cur_idx];
  axis_info.prev_repeat = gm_tensor.axis_size[idx];
}

bool CalculateDmaParams(const TPipe &tpipe, const Tensor &gm_tensor, const Tensor &ub_tensor, bool copy_in,
                        DataCopyParams &param) {
  (void)tpipe;
  if (gm_tensor.axis.size() < ub_tensor.vectorized_axis.size()) {
    return false;
  }
  AxisInfo axis_info;
  MergeInfo merge_info;

  int64_t vec_cur_idx = ub_tensor.vectorized_axis.size() - 1;
  bool has_non_zero_axis = false;
  while (vec_cur_idx >= 0) {
    for (int64_t i = static_cast<int64_t>(gm_tensor.axis.size() - 1); i > -1; i--) {
      if (vec_cur_idx < 0) {
        break;
      }
      if (gm_tensor.axis[i] != ub_tensor.vectorized_axis[vec_cur_idx]) {
        continue;
      }
      // 如果当前轴gm和ub上对应的stride均为0，如果前序轴的stride不为1并且为copy_in流程，则保留当前轴
      bool ignore_zero_axis = has_non_zero_axis || vec_cur_idx == 0 ||
                              ub_tensor.vectorized_strides[vec_cur_idx - 1] == One ||
                              ub_tensor.vectorized_strides[vec_cur_idx - 1] == Zero;
      if (gm_tensor.axis_strides[i] == Zero && ub_tensor.vectorized_strides[vec_cur_idx] == Zero && ignore_zero_axis) {
        vec_cur_idx--;
        continue;
      }
      has_non_zero_axis = true;
      ascir::SizeExpr cur_axis_stride = axis_info.prev_axis_stride * axis_info.prev_repeat;
      ascir::SizeExpr cur_vectorized_axis_stride = axis_info.prev_vectorized_axis_stride * axis_info.prev_repeat;
      if (cur_axis_stride != gm_tensor.axis_strides[i] ||
          cur_vectorized_axis_stride != ub_tensor.vectorized_strides[vec_cur_idx]) {
        UpdateCalculatedDmaStatus(gm_tensor, ub_tensor, i, vec_cur_idx, axis_info, merge_info);
        vec_cur_idx--;
        continue;
      }

      if (merge_info.merge_repeats.empty()) {
        UpdateCalculatedDmaStatus(gm_tensor, ub_tensor, i, vec_cur_idx, axis_info, merge_info);
        vec_cur_idx--;
        continue;
      }
      ascir::SizeExpr product = gm_tensor.axis_size[i] * merge_info.merge_repeats.back();
      axis_info.prev_repeat = product;
      merge_info.merge_repeats.pop_back();
      merge_info.merge_repeats.push_back(product);
      vec_cur_idx--;
    }
  }
  std::reverse(merge_info.merge_repeats.begin(), merge_info.merge_repeats.end());
  std::reverse(merge_info.merge_gm_strides.begin(), merge_info.merge_gm_strides.end());
  std::reverse(merge_info.merge_ub_strides.begin(), merge_info.merge_ub_strides.end());
  SetDataCopyParams(merge_info.merge_repeats, merge_info.merge_gm_strides, merge_info.merge_ub_strides, param);
  return true;
}

static void SetDmaParams(const TPipe &tpipe, const DataCopyParams &data_copy_param, DmaParams &dma_param, bool copy_in,
                         bool need_swap = false) {
  int64_t total_len = data_copy_param.repeats.size();
  if (total_len <= kDmaMaxLen && need_swap) {
    GELOGI("Can't swap data copy outer_for.");
    return;
  }
  if (total_len == 1) {
    dma_param.block_count = "1";
    dma_param.block_len = tpipe.tiler.ActualSize(data_copy_param.repeats[0]);
    dma_param.src_stride = "0";
    dma_param.dst_stride = "0";
  } else if (total_len >= kDmaMaxLen) {
    int64_t block_count_idx = need_swap ? (total_len - kAxisIndex3) : (total_len - kAxisIndex2);
    // 双切分场景切分在尾轴时，尾块在ub内存在跳写，尾轴上一根轴的stride为尾轴整块向32B对齐的值，因此计算ub内的stride时
    // merge_ub_stride需要调用Size接口，merge_repeats需要调用ActualSize接口
    std::string src_gm_stride =
        tpipe.tiler.ActualSize(data_copy_param.gm_strides[block_count_idx] - data_copy_param.repeats[total_len - 1]);
    std::string src_ub_stride = tpipe.tiler.Size(data_copy_param.ub_strides[block_count_idx]) + " - " +
                                tpipe.tiler.ActualSize(data_copy_param.repeats[total_len - 1]);
    std::string src_stride = copy_in ? src_gm_stride : src_ub_stride;

    std::string dst_ub_stride = tpipe.tiler.Size(data_copy_param.ub_strides[block_count_idx]) + " - " +
                                tpipe.tiler.ActualSize(data_copy_param.repeats[total_len - 1]);
    std::string dst_gm_stride =
        tpipe.tiler.ActualSize(data_copy_param.gm_strides[block_count_idx] - data_copy_param.repeats[total_len - 1]);
    std::string dst_stride = copy_in ? dst_ub_stride : dst_gm_stride;

    dma_param.block_count = tpipe.tiler.ActualSize(data_copy_param.repeats[block_count_idx]);
    dma_param.block_len = tpipe.tiler.ActualSize(data_copy_param.repeats[total_len - 1]);
    dma_param.src_stride = src_stride;
    dma_param.dst_stride = dst_stride;
  }
}

static void CreateDmaCallInner(const TPipe &tpipe, const Tensor &input, const Tensor &output, const string &gm_offset,
                               const DataCopyParams &param, const ApiAttr &api_attr, std::stringstream &ss,
                               bool copy_in, bool need_swap) {
  int64_t total_len = param.repeats.size();
  std::vector<ascir::SizeExpr> gm_stride(param.gm_strides.begin(), param.gm_strides.end() - kAxisIndex3);
  std::vector<ascir::SizeExpr> ub_stride(param.ub_strides.begin(), param.ub_strides.end() - kAxisIndex3);
  std::vector<ascir::SizeExpr> repeats(param.repeats.begin(), param.repeats.end() - kAxisIndex3);
  if (need_swap) {
    gm_stride.emplace_back(param.gm_strides[total_len - kDmaMaxLen]);
    ub_stride.emplace_back(param.ub_strides[total_len - kDmaMaxLen]);
    repeats.emplace_back(param.repeats[total_len - kDmaMaxLen]);
  } else {
    gm_stride.emplace_back(param.gm_strides[total_len - kAxisIndex3]);
    ub_stride.emplace_back(param.ub_strides[total_len - kAxisIndex3]);
    repeats.emplace_back(param.repeats[total_len - kAxisIndex3]);
  }
  std::string gm_inner_offset = CalcInnerOffset(tpipe, gm_stride);
  std::string ub_inner_offset = CalcInnerOffset(tpipe, ub_stride);
  DmaParams dma_param;
  SetDmaParams(tpipe, param, dma_param, copy_in, need_swap);
  std::stringstream ss1;
  std::stringstream ss2;
  if (copy_in) {
    ss1 << "DataCopyPadExtend(" << output << "[" << ub_inner_offset << "], " << input << "[" << gm_offset << " + "
        << tpipe.tiler.Size(api_attr.offset) << " + " << gm_inner_offset << "], " << dma_param.block_count << ", "
        << dma_param.block_len << ", " << dma_param.src_stride << ", " << dma_param.dst_stride << ");" << std::endl;
  } else {
    ss1 << "DataCopyPadExtend(" << output << "[" << gm_offset << " + " << tpipe.tiler.Size(api_attr.offset) << " + "
        << gm_inner_offset << "], " << input << "[" << ub_inner_offset << "], " << dma_param.block_count << ", "
        << dma_param.block_len << ", " << dma_param.src_stride << ", " << dma_param.dst_stride << ");" << std::endl;
  }
  CreateOuterFor(tpipe, repeats, ss1, ss2, 0);
  ascir::SizeExpr last_two_repeat = param.repeats[total_len - kDmaMaxLen];
  ascir::SizeExpr last_three_repeat = param.repeats[total_len - kAxisIndex3];
  if (need_swap) {
    ss << "if (" << tpipe.tiler.ActualSize(last_two_repeat) << " < " << tpipe.tiler.ActualSize(last_three_repeat)
       << " ) { " << std::endl
       << ss2.str() << "} else { " << std::endl;
  } else {
    ss << ss2.str() << "}" << std::endl;
  }
}

static void CreateDmaCall(const TPipe &tpipe, const Tensor &input, const Tensor &output, const string &gm_offset,
                          const DataCopyParams &param, const ApiAttr &api_attr, std::stringstream &ss, bool copy_in) {
  CreateDmaCallInner(tpipe, input, output, gm_offset, param, api_attr, ss, copy_in, true);
  CreateDmaCallInner(tpipe, input, output, gm_offset, param, api_attr, ss, copy_in, false);
}

Status LoadApiCall(const std::string &api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                   const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                   const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                   std::string &result) {
  (void)api_attr;
  (void)api_name;
  std::stringstream ss;
  const auto &gm = inputs[0].get();
  const auto &ub = outputs[0].get();
  DataCopyParams param;
  (void)CalculateDmaParams(tpipe, ub, ub, true, param);
  std::string gm_offset = ub.is_ub_scalar ? "0" : tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides);
  if (param.repeats.size() <= kDmaMaxLen) {
    DmaParams dma_param;
    SetDmaParams(tpipe, param, dma_param, true);
    ss << "DataCopyPadExtend(" << ub << ", " << gm << "[" << gm_offset << " + " << tpipe.tiler.Size(api_attr.offset)
       << "], " << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ");" << std::endl;
  } else {
    CreateDmaCall(tpipe, gm, ub, gm_offset, param, api_attr, ss, true);
  }

  result = ss.str();
  return ge::SUCCESS;
}

static Status StoreApiCall(const std::string &api_name, const TPipe &tpipe,
                           const std::vector<ascir::AxisId> &current_axis,
                           const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                           const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                           std::string &result) {
  (void)api_name;
  std::stringstream ss;
  const auto &gm = outputs[0].get();
  const auto &ub = inputs[0].get();
  DataCopyParams param;

  bool status = CalculateDmaParams(tpipe, gm, gm, false, param);
  GE_ASSERT_TRUE(status, "CalculateDmaParams failed");
  std::string gm_offset = tpipe.tiler.Offset(current_axis, gm.axis, gm.axis_strides);
  if (param.repeats.size() <= kDmaMaxLen) {
    DmaParams dma_param;
    SetDmaParams(tpipe, param, dma_param, false);
    ss << "DataCopyPadExtend(" << gm << "[" << gm_offset << " + " << tpipe.tiler.Size(api_attr.offset) << "], " << ub
       << ", " << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ");" << std::endl;
  } else {
    CreateDmaCall(tpipe, ub, gm, gm_offset, param, api_attr, ss, false);
  }

  if (ub.is_load_link_store_and_vec) {
    std::string offset = api_attr.offset.Str().get();
    GELOGD("offset:%s", offset.c_str());
    offset = GenValidName(offset);
    std::hash<std::string> hasher;
    size_t hasher_value = hasher(offset);
    std::stringstream ss_event_id;
    std::stringstream ss_sync_flag_id;
    ss_event_id << ub << "_e_mte3_2_mte2_" << offset;
    ss_sync_flag_id << ub << "_s_mte3_2_mte2_" << offset;
    ss << "auto " << ss_event_id.str() << " = tpipe.AllocEventID<HardEvent::MTE3_MTE2>();" << std::endl;
    ss << "TQueSync<PIPE_MTE3, PIPE_MTE2> " << ss_sync_flag_id.str() << ";" << std::endl;
    ss << ss_sync_flag_id.str() << ".SetFlag(" << ss_event_id.str() << ");" << std::endl;
    ss << ss_sync_flag_id.str() << ".WaitFlag(" << ss_event_id.str() << ");" << std::endl;
    ss << "tpipe.ReleaseEventID<HardEvent::MTE3_MTE2>(" << ss_event_id.str() << ");" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

static void BroadcastScalar(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &in,
                            const Tensor &out, std::string &result) {
  std::stringstream ss;
  std::string int64_tmp_buf;
  if (in.dtype == ge::DT_INT64 || in.dtype == ge::DT_UINT64) {
    int64_tmp_buf = ", " + tpipe.tmp_buf.name;
  }
  if (in.is_constant) {
    ss << "Duplicate(" << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], " << in.name
       << ", " << out.actual_size << int64_tmp_buf << ");" << std::endl;
  } else if (in.is_ub_scalar) {
    ss << "Duplicate(" << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], "
       << in.ub_scalar_name << ", " << out.actual_size << int64_tmp_buf << ");" << std::endl;
  } else {
    if (in.position == ge::Position::kPositionVecIn) {
      std::string event_id = in.name + "_event_id";
      ss << "event_t " << event_id << " = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));"
         << std::endl;
      ss << "SetFlag<HardEvent::MTE2_S>(" << event_id << ");" << std::endl;
      ss << "WaitFlag<HardEvent::MTE2_S>(" << event_id << ");" << std::endl;
    }
    ss << "Duplicate(" << out << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, out) << "], " << in
       << ".GetValue(0), " << out.actual_size << int64_tmp_buf << ");" << std::endl;
  }
  result = ss.str();
}

// 对每个分组进行合并
static std::string GetFormerMergedSize(const TPipe &tpipe, const Tensor &tensor,
                                       const std::pair<bool, std::vector<uint32_t>> &merge_group,
                                       const bool &is_input) {
  bool is_brc_group = merge_group.first;
  if (is_brc_group && is_input) {
    return "1";
  }
  std::stringstream ss;
  for (size_t i = 0; i < merge_group.second.size(); i++) {
    GetOneAxisSize(tpipe, tensor, merge_group.second[i], ss);
    if (i != merge_group.second.size() - 1) {
      ss << " * ";
    }
  }
  return ss.str();
}

static std::string GetLatterMergedSize(const TPipe &tpipe, const Tensor &tensor,
                                       const std::vector<std::pair<bool, std::vector<uint32_t>>> &merge_groups,
                                       const bool &is_input) {
  bool is_brc_group = merge_groups.back().first;
  if (is_brc_group && is_input) {
    return "1";
  }
  std::vector<uint32_t> last_group = merge_groups.back().second;
  uint32_t last_group_size = last_group.size();
  uint32_t idx = 0;
  if (last_group_size == 1) {
    // 最后一个分组只有一根轴，此时需要向前一个分组去借轴
    if (merge_groups.size() == 1) {
      return "0";
    }
    idx = merge_groups[merge_groups.size() - kAxisIndex2].second.back();
  } else {
    idx = last_group[last_group_size - kAxisIndex2];
  }
  ascir::SizeExpr last_dim_size = tensor.vectorized_strides[idx];

  std::stringstream ss;
  for (size_t i = 0; i < last_group_size - 1; i++) {
    GetOneAxisSize(tpipe, tensor, last_group[i], ss);
    ss << " * ";
  }
  ss << tpipe.tiler.Size(last_dim_size);
  return ss.str();
}

static void BroadcastAllCommonAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                   const Tensor &input, const Tensor &output, std::string &result) {
  std::stringstream ss;
  std::string dtype_name;
  Tensor::DtypeName(output.dtype, dtype_name);
  ss << "DataCopy(" << output << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, output) << "], " << input
     << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, input) << "], " << KernelUtils::SizeAlign() << "("
     << output.actual_size << ", 32 / sizeof(" << dtype_name << "))"
     << ");" << std::endl;
  result = ss.str();
}

static Status DimensionCollapse(const Tensor &input, const Tensor &output,
                                std::vector<std::pair<bool, std::vector<uint32_t>>> &result, uint32_t &broadcast_num) {
  if (input.vectorized_axis.size() != output.vectorized_axis.size()) {
    GELOGE(ge::FAILED, "Codegen broadcast input vec axis size[%zu] not equal output vec axis size[%zu]",
           input.vectorized_axis.size(), output.vectorized_axis.size());
    return ge::FAILED;
  }

  std::vector<uint32_t> tmp;
  ascir::SizeExpr prev_input_repeat = Zero;
  ascir::SizeExpr prev_output_repeat = Zero;
  size_t pos = 0;

  for (; pos < input.vectorized_axis.size(); pos++) {
    ascir::SizeExpr input_stride = input.vectorized_strides[pos];
    ascir::SizeExpr output_stride = output.vectorized_strides[pos];
    if (input_stride == 0 && output_stride == 0) {
      continue;
    }
    prev_input_repeat = input.axis_size[input.vectorized_axis_pos[pos]];
    prev_output_repeat = output.axis_size[output.vectorized_axis_pos[pos]];
    break;
  }

  if (pos >= input.vectorized_axis.size()) {
    return ge::FAILED;
  }

  tmp.push_back(pos);
  pos++;
  bool prev_status = prev_input_repeat != prev_output_repeat;
  for (; pos < input.vectorized_axis.size(); pos++) {
    ascir::SizeExpr cur_input_stride = input.vectorized_strides[pos];
    ascir::SizeExpr cur_output_stride = output.vectorized_strides[pos];
    if (cur_input_stride == 0 && cur_output_stride == 0) {
      continue;
    }
    auto &cur_input_repeat = input.axis_size[input.vectorized_axis_pos[pos]];
    auto &cur_output_repeat = output.axis_size[output.vectorized_axis_pos[pos]];
    bool cur_status = cur_input_repeat != cur_output_repeat;
    if (cur_status != prev_status) {
      broadcast_num = prev_status ? broadcast_num + 1 : broadcast_num;
      result.push_back({prev_status, tmp});
      tmp = {static_cast<uint32_t>(pos)};
      prev_status = cur_status;
    } else {
      tmp.push_back(pos);
    }
  }
  broadcast_num = prev_status ? broadcast_num + 1 : broadcast_num;
  result.push_back({prev_status, tmp});
  return ge::SUCCESS;
}

static bool IsBroadcastConstantTensor(const Tensor &tensor) {
  if (tensor.is_constant) {
    return true;
  }
  bool tensor_constant = true;
  for (size_t i = 0; i < tensor.vectorized_axis.size(); i++) {
    auto &src_repeat = tensor.axis_size[tensor.vectorized_axis_pos[i]];
    if (src_repeat != 1) {
      tensor_constant = false;
      break;
    }
  }
  return tensor_constant;
}

static std::string BroadcastGetLastDimStride(const TPipe &tpipe, const Tensor &tensor,
                                             const std::vector<std::pair<bool, std::vector<uint32_t>>> &merge_groups) {
  auto &last_merge_group = merge_groups.back();
  bool is_brc_group = last_merge_group.first;
  if (!is_brc_group) {
    return "1";
  }
  if (merge_groups.size() <= 1) {
    return "1";
  }
  auto &last_former_merge_group = merge_groups[merge_groups.size() - kAxisIndex2];
  uint32_t idx = last_former_merge_group.second.back();
  ascir::SizeExpr last_dim_stride = tensor.vectorized_strides[idx];
  return tpipe.tiler.Size(last_dim_stride);
}

static void GetBroadcastSizeParameters(const TPipe &tpipe, const Tensor &tensor,
                                       const std::vector<std::pair<bool, std::vector<uint32_t>>> &merge_groups,
                                       const bool &is_input, std::vector<std::string> &repeat_sizes) {
  for (size_t i = 0; i < merge_groups.size(); i++) {
    if (i != merge_groups.size() - 1) {
      repeat_sizes[i] = GetFormerMergedSize(tpipe, tensor, merge_groups[i], is_input);
    } else {
      repeat_sizes[i] = GetLatterMergedSize(tpipe, tensor, merge_groups, is_input);
    }
  }
}

static void BroadcastOneAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &input,
                             const Tensor &output,
                             const std::vector<std::pair<bool, std::vector<uint32_t>>> &merge_groups,
                             std::string &result) {
  std::vector<std::string> src_size = {"0", "0", "0"};
  std::vector<std::string> dst_size = {"0", "0", "0"};
  GetBroadcastSizeParameters(tpipe, output, merge_groups, true, src_size);
  GetBroadcastSizeParameters(tpipe, output, merge_groups, false, dst_size);
  std::string last_dim_stride = BroadcastGetLastDimStride(tpipe, input, merge_groups);
  std::stringstream ss;
  ss << "Broadcast(" << output << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, output) << "], " << input
     << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, input) << "], " << src_size[kAxisIndex0] << ", "
     << src_size[kAxisIndex1] << ", " << src_size[kAxisIndex2] << ", " << dst_size[kAxisIndex0] << ", "
     << dst_size[kAxisIndex1] << ", " << dst_size[kAxisIndex2] << ", " << tpipe.tmp_buf << ", " << last_dim_stride
     << ");" << std::endl;
  result = ss.str();
}

static void BroadcastTwoAxis(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &input,
                             const Tensor &output,
                             const std::vector<std::pair<bool, std::vector<uint32_t>>> &merge_groups,
                             std::string &result) {
  const auto vectorize_axis_size = merge_groups.size();
  std::vector<std::string> src_size(vectorize_axis_size, "0");
  std::vector<std::string> dst_size(vectorize_axis_size, "0");
  GetBroadcastSizeParameters(tpipe, output, merge_groups, true, src_size);
  GetBroadcastSizeParameters(tpipe, output, merge_groups, false, dst_size);
  std::string last_dim_stride = BroadcastGetLastDimStride(tpipe, input, merge_groups);
  if (vectorize_axis_size == kAxisSizeThree) {
    src_size.insert(src_size.begin(), "1");
    dst_size.insert(dst_size.begin(), "1");
  }
  std::stringstream ss;
  ss << "Broadcast(" << output << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, output) << "], " << input
     << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, input) << "], " << src_size[kAxisIndex0] << ", "
     << src_size[kAxisIndex1] << ", " << src_size[kAxisIndex2] << ", " << src_size[kAxisIndex3] << ", "
     << dst_size[kAxisIndex0] << ", " << dst_size[kAxisIndex1] << ", " << dst_size[kAxisIndex2] << ", "
     << dst_size[kAxisIndex3] << ", " << tpipe.tmp_buf << ", " << last_dim_stride << ");" << std::endl;
  result = ss.str();
}

Status BroadcastApiCall(const std::string &api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                        std::string &result) {
  (void)api_name;
  (void)api_attr;
  const auto &x = inputs[0].get();
  const auto &y = outputs[0].get();

  // 处理scalar broadcast场景
  if (IsBroadcastConstantTensor(x)) {
    BroadcastScalar(tpipe, current_axis, x, y, result);
    return ge::SUCCESS;
  }

  std::vector<std::pair<bool, std::vector<uint32_t>>> merge_groups;
  uint32_t broadcast_num = 0;
  Status status = DimensionCollapse(x, y, merge_groups, broadcast_num);
  if (status != ge::SUCCESS) {
    GELOGE(ge::FAILED, "BroadcastApiCall do dimension collapse failed.");
    return ge::FAILED;
  }

  // ub内没有broadcast轴，这种场景下，Schedule会删除无效的broadcast节点
  // 为了防止异常场景，依然保留这种特殊处理逻辑
  if (broadcast_num == 0) {
    BroadcastAllCommonAxis(tpipe, current_axis, x, y, result);
    return ge::SUCCESS;
  }

  if (broadcast_num == 1) {
    BroadcastOneAxis(tpipe, current_axis, x, y, merge_groups, result);
    return ge::SUCCESS;
  }

  if (broadcast_num == kDoubleAxisSize &&
      (merge_groups.size() == kAxisSizeThree || merge_groups.size() == kAxisSizeFour)) {
    BroadcastTwoAxis(tpipe, current_axis, x, y, merge_groups, result);
    return ge::SUCCESS;
  }

  GELOGE(ge::FAILED, "BroadcastApiCall don't support multi discontinuous broadcast axis.");
  GELOGE(ge::FAILED, "x_t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s",
         x.name.c_str(), VectorToStr(x.axis).c_str(), VectorToStr(x.axis_size).c_str(),
         VectorToStr(x.axis_strides).c_str(), VectorToStr(x.vectorized_axis).c_str(),
         VectorToStr(x.vectorized_axis_pos).c_str(), VectorToStr(x.vectorized_strides).c_str());
  GELOGE(ge::FAILED, "y_t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s",
         y.name.c_str(), VectorToStr(y.axis).c_str(), VectorToStr(y.axis_size).c_str(),
         VectorToStr(y.axis_strides).c_str(), VectorToStr(y.vectorized_axis).c_str(),
         VectorToStr(y.vectorized_axis_pos).c_str(), VectorToStr(y.vectorized_strides).c_str());
  return ge::FAILED;
}

static std::string GetNonLastAxisMergeSize(const TPipe &tpipe, const Tensor &tensor) {
  std::stringstream ss;
  const size_t non_last_axis_size = tensor.vectorized_axis.size() - 1;
  for (size_t i = 0; i < non_last_axis_size; ++i) {
    GetOneAxisSize(tpipe, tensor, i, ss);
    if (i != non_last_axis_size - 1) {
      ss << " * ";
    }
  }
  return ss.str();
}

static std::string GetLastAxisSize(const TPipe &tpipe, const Tensor &tensor) {
  auto axis_pos = tensor.vectorized_axis_pos[tensor.vectorized_axis_pos.size() - 1];
  ascir::AxisId axis_id = tensor.vectorized_axis[tensor.vectorized_axis.size() - 1];
  if (tpipe.tiler.GetAxis(axis_id).type != ascir::Axis::Type::kAxisTypeTileInner ||
      tensor.vectorized_axis[0] == axis_id) {
    return tpipe.tiler.ActualSize(tensor.axis_size[axis_pos]);
  }
  return tpipe.tiler.Size(tensor.axis_size[axis_pos]);
}

Status RemovePadApiCall(const std::string &api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                        std::string &result) {
  (void)api_name;
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  std::string dtype_name;
  Tensor::DtypeName(y.dtype, dtype_name);
  std::string non_last_axis_size = GetNonLastAxisMergeSize(tpipe, x);
  std::string x_last_axis_size = GetLastAxisSize(tpipe, x);
  std::string y_last_axis_size = GetLastAxisSize(tpipe, y);
  if (non_last_axis_size.empty()) {
    ss << "RemovePadExtend(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << y_last_axis_size << ", "
       << KernelUtils::SizeAlign() << "(" << x_last_axis_size << ", 32 / sizeof(" << dtype_name << "))"
       << ");" << std::endl;
  } else {
    ss << "RemovePadExtend(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << y_last_axis_size << ", "
       << KernelUtils::SizeAlign() << "(" << x_last_axis_size << ", 32 / sizeof(" << dtype_name << "))"
       << ", " << non_last_axis_size << ");" << std::endl;
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status ZerosLikeApicall(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                        const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                        const std::vector<std::reference_wrapper<const Tensor>> &outputs, const ApiAttr &api_attr,
                        std::string &result) {
  (void)binaryname;
  (void)api_attr;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(y.dtype));
  std::string int64_tmp_buf = "";
  if (y.dtype == ge::DT_INT64) {
    int64_tmp_buf = ", " + tpipe.tmp_buf.name;
  }
  ss << "Duplicate(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], (" << dtype_name
     << ")0, " << x.actual_size << int64_tmp_buf << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status ApiCall::PreProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                           const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                           std::string &result) const {
  stringstream ss;
  GE_ASSERT_TRUE((outputs.size() == 1U), "ub_scalar support one output, actual %zu output", outputs.size());
  const auto &ub = outputs[0].get();
  if (ub.is_ub_scalar && !current_axis.empty()) {
    const auto loop_axis = tpipe.tiler.GetAxis(current_axis.back());
    GELOGD("t_name:%s, loop_axis_name:%s", ub.Str().c_str(), loop_axis.Str().c_str());
    ss << "if (" << loop_axis << " < 1) {" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status ApiCall::PostProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                            std::string &result) const {
  (void)tpipe;
  stringstream ss;
  GE_ASSERT_TRUE((outputs.size() == 1U), "ub_scalar support one output, actual %zu output", outputs.size());
  const auto &ub = outputs[0].get();
  if (ub.is_ub_scalar && !current_axis.empty()) {
    GELOGD("t_name:%s, need_gen_get_value_of_ub_scalar:%d", ub.Str().c_str(),
           static_cast<int32_t>(ub.need_gen_get_value_of_ub_scalar));
    // 生成ub_scalar的变量初始化定义
    if (ub.need_gen_get_value_of_ub_scalar) {
      std::string sync_type = (this->type == Load::Type) ? "MTE2_S" : "V_S";
      ss << "event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::";
      ss << sync_type;
      ss << "));" << std::endl;

      ss << "SetFlag<HardEvent::";
      ss << sync_type;
      ss << ">(eventID);" << std::endl;

      ss << "WaitFlag<HardEvent::";
      ss << sync_type;
      ss << ">(eventID);" << std::endl;

      std::string tmp;
      GE_CHK_STATUS_RET(ub.InitUbScalar(tmp));
      ss << tmp;
    }

    ss << "}" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status ApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         std::string &result) const {
  using Funcptr = std::function<int32_t(std::string, const TPipe &, const std::vector<ascir::AxisId> &,
                                        const std::vector<std::reference_wrapper<const Tensor>> &,
                                        const std::vector<std::reference_wrapper<const Tensor>> &,
                                        const ApiAttr &api_attr, std::string &result)>;
  map<std::string, pair<std::string, Funcptr>> type2apicall = {
      {Load::Type, {"Load", LoadApiCall}},
      {Store::Type, {"Store", StoreApiCall}},
      {Broadcast::Type, {"Broadcast", BroadcastApiCall}},

      {Nop::Type, {"Nop", NopApicall}},
      {Cast::Type, {"Cast", CastApicall}},
      {Abs::Type, {"Abs", UnaryApicall}},
      {Exp::Type, {"Exp", UnaryApicall}},
      {Ln::Type, {"Ln", UnaryApicall}},
      {Sqrt::Type, {"Sqrt", UnaryApicall}},
      {Rsqrt::Type, {"RsqrtExtend", UnaryApiTmpCall}},
      {Neg::Type, {"Neg", NegApicall}},
      {Relu::Type, {"Relu", UnaryApicall}},
      {Reciprocal::Type, {"ReciprocalExtend", UnaryApiTmpCall}},
      {Sign::Type, {"SignExtend", UnaryApiTmpCall}},
      {Isnan::Type, {"IsnanExtend", UnaryApicallNeedTmpbufAndDtypeWidthChanged}},
      {IsFinite::Type, {"IsFiniteExtend", UnaryApicallNeedTmpbufAndDtypeWidthChanged}},
      {LogicalNot::Type, {"LogicalNot", UnaryApiTmpCall}},

      {Max::Type, {"Max", NonDichotomyReduceApicall}},
      {Sum::Type, {"Sum", NonDichotomyReduceApicall}},
      {Min::Type, {"Min", NonDichotomyReduceApicall}},
      {Mean::Type, {"Mean", NonDichotomyReduceApicall}},
      {Prod::Type, {"Prod", NonDichotomyReduceApicall}},
      {Any::Type, {"Any", NonDichotomyReduceApicall}},
      {All::Type, {"All", NonDichotomyReduceApicall}},

      {Where::Type, {"Where", WhereApicall}},
      {Select::Type, {"Where", WhereApicall}},
      {RemovePad::Type, {"RemovePad", RemovePadApiCall}},

      {Ge::Type, {"GE", CompareApicall}},
      {Eq::Type, {"EQ", CompareApicall}},
      {Ne::Type, {"NE", CompareApicall}},
      {Gt::Type, {"GT", CompareApicall}},
      {Le::Type, {"LE", CompareApicall}},
      {Lt::Type, {"LT", CompareApicall}},
      {Sigmoid::Type, {"SigmoidExtend", UnaryApiTmpCall}},
      {Ub2ub::Type, {"DataCopy", UnaryApicall}},
  };

  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }

  stringstream ss;
  auto it = type2apicall.find(this->type);
  GE_CHK_BOOL_RET_STATUS(it != type2apicall.end(), ge::FAILED, "Codegen unsupported API call:%s",
                         type.c_str());

  // apicall pre process
  std::string pre_result;
  GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                    "Codegen generate API call pre_p failed");
  ss << pre_result;

  auto &[api_name, func] = it->second;
  std::string local_result;
  GE_CHK_STATUS_RET(func(api_name, tpipe, current_axis, input_tensors, output_tensors, this->api_attr, local_result),
                    "Codegen generate API call failed, api_name: %s", api_name.c_str());
  ss << local_result;

  // apicall post precess
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

static bool IsFirstRead(const ApiCall &call, const ApiTensor &tensor) {
  return !tensor.reads.empty() && tensor.reads[0] == &call;
}

bool IsUnitFirstRead(const ApiCall &call, const ApiTensor &tensor) {
  for (auto r : tensor.reads) {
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

static bool IsLastRead(const ApiCall &call, const ApiTensor &tensor) {
  return !tensor.reads.empty() && tensor.reads.back() == &call;
}

static bool IsInplaceOutput(const ApiCall &call, const ApiTensor &tensor) {
  for (auto in : call.inputs) {
    if (in->reuse_next == &tensor) {
      return true;
    }
  }
  return false;
}

static bool IsInShareQue(const ApiTensor &tensor) {
  return (tensor.share_prev != nullptr) || (tensor.share_next != nullptr);
}

static bool IsFirstShare(const ApiTensor &tensor) {
  return (tensor.share_prev == nullptr);
}

static bool IsLastShare(const ApiTensor &tensor) {
  return (tensor.share_next == nullptr);
}

static bool IsReuseWithDefine(const ApiTensor &tensor) {
  if (tensor.reuse_from == nullptr) {
    return true;
  }
  if (tensor.reuse_from->write == nullptr) {
    return false;
  }
  ascir::AxisId cur_axis = tensor.write->axis;
  ascir::AxisId reuse_axis = tensor.reuse_from->write->axis;
  bool with_define = cur_axis == reuse_axis ? false : true;
  return with_define;
}

/*
 * que共用只存在于 多个load的输出连接同一vec运算算子的输入场景
 *  load0 load1 load2
 *     \   |     /
 *        vec
 *
 * load0 load1 load2 的输出共用一个que
 */
BoolType ApiCall::WaitShareInputs(const TPipe &tpipe, const ApiTensor *in, const Tensor t,
                                  std::stringstream &ss) const {
  if (IsInShareQue(*in)) {
    if (in->share_prev == nullptr && IsFirstRead(*this, *in)) {
      auto t_que = tpipe.GetQue(t.que_id);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
      ss << t_que->DequeBuf(false);
    }
    return BoolType::TRUE;
  }
  return BoolType::FALSE;
}

BoolType ApiCall::AllocShareOutputs(const TPipe &tpipe, const ApiTensor &out, const Tensor t,
                                    std::stringstream &ss) const {
  std::string relative_offset;
  if (IsFirstShare(out)) {
    // 第一个share tensor 或 仅复用的tenosr 初始化为 uint32_t q<id>_reuse<id>_offset = 0;
    ss << t.que_share_offset.Define("0") << std::endl;
  }
  if (IsInShareQue(out)) {
    if (this->unit == ge::ComputeUnit::kUnitMTE2 && t.position == ge::Position::kPositionVecIn) {
      if (out.reuse_from != nullptr && out.share_prev == nullptr) {
        bool with_define = IsReuseWithDefine(out);
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf(with_define);
      } else if (out.reuse_from == nullptr && out.share_prev == nullptr) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf();
      }
    }
    if (!IsFirstShare(out)) {
      auto tensor_ptr = tpipe.GetTensor(out.share_prev->id);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(tensor_ptr == nullptr, BoolType::FAILED, "Check[Param] tensor_ptr is nullptr");
      auto prev_tensor = *tensor_ptr;
      auto size = ge::GetSizeByDataType(prev_tensor.dtype);
      relative_offset = t.que_share_offset.name + " + " + prev_tensor.size.name + " * " + std::to_string(size);
      ss << t.que_share_offset.Assign(relative_offset);
      ss << std::endl;
    }
    return BoolType::TRUE;
  }
  return BoolType::FALSE;
}

bool ApiCall::WaitInputVector(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const {
  if (t.position == ge::Position::kPositionVecIn && IsFirstRead(*this, *in)) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->DequeBuf(false);
  } else if (t.position == ge::Position::kPositionVecCalc && IsFirstRead(*this, *in)) {
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  } else if (t.position == ge::Position::kPositionVecOut && IsUnitFirstRead(*this, *in)) {
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  }
  return true;
}

bool ApiCall::WaitInputMte(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const {
  // 1. load->store 2. load->store store 3. load->vec store store
  if (this->type == Store::Type && in->write->type == Load::Type && IsUnitFirstRead(*this, *in)) {
    ss << tpipe.SyncMte2ToMte3(t) << std::endl;
  }
  if ((t.position == ge::Position::kPositionVecOut) && IsUnitFirstRead(*this, *in)) {
    // 1. vec->store 2. vec->vec store store 3. vec->store vec store
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->DequeBuf(false);
  } else if ((t.position == ge::Position::kPositionVecIn) && IsFirstRead(*this, *in)) {
    // 1. load->store
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->DequeBuf(false);
  } else if (t.position == ge::Position::kPositionGM && IsUnitFirstRead(*this, *in) && in->write->type == Store::Type) {
    // store->workspace->load
    ss << tpipe.SyncMte3ToMte2(t) << std::endl;
  }
  return true;
}

bool ApiCall::WaitInputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<int64_t> handled_tensors;
  for (auto in : this->inputs) {
    auto it = std::find(handled_tensors.begin(), handled_tensors.end(), in->id);
    if (it != handled_tensors.end()) {
      GELOGI("WaitInputs tensor id[%ld] from same tensor", in->id);
      continue;
    }
    handled_tensors.push_back(in->id);
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    if (this->unit == ge::ComputeUnit::kUnitVector) {
      BoolType ret = this->WaitShareInputs(tpipe, in, t, ss);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == BoolType::FAILED, false, "Func WaitShareInputs return FAILED");
      if (ret == BoolType::TRUE) {
        continue;
      }
      GE_CHK_BOOL_RET_SPECIAL_STATUS(!this->WaitInputVector(tpipe, in, t, ss), false,
                                     "Func WaitInputVector return false");
    } else if (this->unit == ge::ComputeUnit::kUnitMTE2) {
      GE_CHK_BOOL_RET_SPECIAL_STATUS(!this->WaitInputMte(tpipe, in, t, ss), false, "Func WaitInputMte return false");
    }
  }
  return true;
}

Status ApiCall::HandleVecOutAlloc(const TPipe &tpipe, const ApiTensor &out, const Tensor &t, std::stringstream &ss,
                                  bool with_define) const {
  if (IsInplaceOutput(*this, out)) {
    return ge::SUCCESS;
  }
  if (out.reuse_from == nullptr) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->AllocBuf();
    return ge::SUCCESS;
  }
  if (out.reuse_from->write->unit == ge::ComputeUnit::kUnitVector) {
    auto tensor_ptr = tpipe.GetTensor(out.reuse_from->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    if (tensor_ptr->position == ge::Position::kPositionVecOut) {
      auto t_que = tpipe.GetQue(t.que_id);
      GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
      ss << t_que->AllocBuf(with_define);
    } else {
      ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    }
    return ge::SUCCESS;
  }
  if (out.reuse_from->write->unit == ge::ComputeUnit::kUnitMTE2) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->AllocBuf(with_define);
  }
  return ge::SUCCESS;
}

Status ApiCall::AllocOutputs(const TPipe &tpipe, std::stringstream &ss, bool create_sync) const {
  if (!create_sync) {
    return ge::SUCCESS;
  }
  for (auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    auto t = *tensor_ptr;

    if (t.alloc_type == ge::AllocType::kAllocTypeBuffer) {
      if (out.reuse_from != nullptr) {
        ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
      }
      ss << tpipe.TensorActualSizeCalc(t.id);
      std::string tmp;
      if (!t.no_need_realloc) {
        GE_CHK_STATUS_RET(tpipe.TensorAlloc(t, tmp), "Codegen alloc tensor failed");
      }
      ss << tmp;
      continue;
    }
    if (t.alloc_type != ge::AllocType::kAllocTypeQueue) {
      continue;
    }
    bool with_define = IsReuseWithDefine(out);
    BoolType ret = this->AllocShareOutputs(tpipe, out, t, ss);
    GE_CHK_BOOL_RET_STATUS(ret != BoolType::FAILED, ge::FAILED, "AllocShareOutputs return BoolType::FAILED");
    if (ret == BoolType::TRUE) {
      GELOGI("tensor id %ld alloc with share", out.id);
    } else if (this->unit == ge::ComputeUnit::kUnitMTE2 && t.position == ge::Position::kPositionVecIn) {
      if (out.reuse_from != nullptr) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf(with_define);
      } else {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf();
      }
    } else if (this->unit == ge::ComputeUnit::kUnitVector && t.position == ge::Position::kPositionVecOut) {
      if (HandleVecOutAlloc(tpipe, out, t, ss, with_define) != ge::SUCCESS) {
        return ge::FAILED;
      }
    } else if (this->unit == ge::ComputeUnit::kUnitVector && t.position == ge::Position::kPositionVecCalc) {
      if (out.reuse_from == nullptr) {
        // vec ..> store
        // vec ..> vec ..> store
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf();
      } else {
        auto tensor_ptr = tpipe.GetTensor(out.reuse_from->id);
        GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
        if (tensor_ptr->position == ge::Position::kPositionVecOut) {
          // vec -> store -> free ..> alloc -> vec
          auto t_que = tpipe.GetQue(t.que_id);
          GE_CHK_BOOL_RET_STATUS(t_que != nullptr, ge::FAILED, "Codegen que[%ld] not found", t.que_id);
          ss << t_que->AllocBuf(with_define);
        } else {
          // load ..> vec
          // vec ..> vec
          ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
        }
      }
    } else {
      std::runtime_error("Unsupported case.");
    }
    ss << tpipe.TensorActualSizeCalc(t.id);
    std::string tmp;
    if (!(t.alloc_type == ge::AllocType::kAllocTypeBuffer && t.no_need_realloc)) {
      GE_CHK_STATUS_RET(tpipe.TensorAlloc(t, tmp), "Codegen alloc tensor failed");
    }
    ss << tmp;
  }  // end for
  return ge::SUCCESS;
}

bool ApiCall::SyncOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (IsLastShare(out)) {  // 非共用 或者 最后一个共用
        if (t.position == ge::Position::kPositionVecIn || t.position == ge::Position::kPositionVecOut) {
          auto t_que = tpipe.GetQue(t.que_id);
          GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
          ss << t_que->EnqueBuf();
        }
      }
    }
  }
  return true;
}

bool ApiCall::IsReadOutersideWrite(ascir::AxisId &target_id) const {
  uint64_t count = 0;
  uint64_t total_count = 0;
  int64_t prev_depth = INT64_MAX;
  for (auto output : outputs) {
    for (auto read : output.reads) {
      total_count++;
      if (read->depth < depth) {
        count++;
        target_id = read->depth < prev_depth ? read->axis : target_id;
        prev_depth = read->depth < prev_depth ? read->depth : prev_depth;
      }
    }
  }
  return count == total_count;
}

bool ApiCall::FreeInputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<ascir::QueId> freed_que;
  for (auto in : this->inputs) {
    if (!IsLastRead(*this, *in)) {
      continue;
    }
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    auto reuse_next = in->reuse_next == nullptr ? nullptr : tpipe.GetTensor(in->reuse_next->id);
    auto it = find(freed_que.begin(), freed_que.end(), t.que_id);
    if (it != freed_que.end()) {
      continue;
    }
    if (!IsLastShare(*in)) {
      continue;
    }
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      auto t_que = tpipe.GetQue(t.que_id);
      if (reuse_next == nullptr) {
        // 1 alloc -> load ..> vec ..> vec ..> vec -> free
        // 2 alloc -> vec ..> vec ..> store -> free
        // 3 alloc -> vec ..> store -> free -> alloc ..> vec -> free
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (t.position == ge::Position::kPositionVecOut) {
        // vec ..> store -> free -> alloc -> vec
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (reuse_next != nullptr && reuse_next->position == ge::Position::kPositionVecIn) {
        // alloc -> load -> vec -> free ..> alloc -> load
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      }
    }
  }
  return true;
}

bool ApiCall::FreeUnusedOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<ascir::QueId> freed_que;
  for (auto out : this->outputs) {
    if (out.reads.size() != 0) {
      continue;
    }
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    auto it = find(freed_que.begin(), freed_que.end(), t.que_id);
    if (it != freed_que.end()) {
      continue;
    }
    if (t.alloc_type == ge::AllocType::kAllocTypeQueue) {
      if (out.reuse_next == nullptr && IsLastShare(out)) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (t.position == ge::Position::kPositionVecOut) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      }
    }
  }
  return true;
}

Loop::Loop(const ascir::AxisId axis) : axis_id(axis), parent(nullptr) {}

void Loop::AddLoop(Loop *loop) {
  LoopBody tmp;
  tmp.type = LoopType::LOOP;
  tmp.loop = loop;
  tmp.loop->is_graph_has_reduce_node = this->is_graph_has_reduce_node;
  tmp.loop->is_ar = this->is_ar;
  this->bodys.emplace_back(tmp);
  loop->parent = this;
}

void Loop::AddCall(ApiCall *call) {
  LoopBody tmp;
  tmp.type = LoopType::CALL;
  tmp.call = call;
  this->bodys.emplace_back(tmp);
}

static bool IsReduceOp(const ascir::NodeView &node) {
  return IsOps<Max>(node) || IsOps<Min>(node) || IsOps<Sum>(node) || IsOps<Mean>(node) || IsOps<Prod>(node) ||
         IsOps<All>(node) || IsOps<Any>(node);
}

static bool IsLinkToBrdcst(const ascir::NodeView &node) {
  if (IsOps<Broadcast>(node)) {
    return true;
  }
  if (IsOps<Store>(node) || IsOps<Output>(node) || IsGeneralizeBrcInlineScene(node)
    || node->GetOutDataNodesSize() == 0U) {
    return false;
  }
  for (auto &out : node->outputs()) {
    if (out == nullptr) {
      continue;
    }
    for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      if (IsOps<Broadcast>(next_node) || IsGeneralizeBrcInlineScene(next_node) || IsLinkToBrdcst(next_node)) {
        return true;
      }
    }
  }
  return false;
}

static bool IsRemovePadLinkBroadcast(const ascir::NodeView &node) {
  return IsOps<RemovePad>(node) && node->GetInDataNodesSize() == 1UL && IsOps<Broadcast>(node->GetInDataNodes().at(0));
}

static bool IsLoadNodeSplitB(const ascir::NodeView &node, const Tiler &tiler, std::string &enable_cache_with_condition,
                             bool is_ar, bool is_link_to_brc) {
  auto out = node->outputs[0];
  bool split_b = false;
  std::ostringstream ss;
  int32_t matching_counts = 0;
  int32_t matching_success_counts = 0;
  int32_t matching_success_current = 0;
  for (auto axis : out.attr.vectorized_axis) {
    if (axis == ge::kIdNone || tiler.GetAxis(axis).type != ascir::Axis::Type::kAxisTypeTileInner) {
      continue;
    }
    auto axis_iter = std::find(out.attr.axis.begin(), out.attr.axis.end(), axis);
    if (axis_iter != out.attr.axis.end()) {
      matching_counts++;
      bool res = (out.attr.strides.at(axis_iter - out.attr.axis.begin()) == 0);
      if (res) {
        matching_success_current = matching_counts;
        matching_success_counts++;
      }
      split_b = split_b || res;
    }
  }

  if (matching_success_counts > 1) {
    ss << kEnCacheR;
  } else if (matching_success_counts == 1) {
    const bool enableCacheA = (matching_success_current == 1 && is_ar) || (matching_success_current != 1 && !is_ar);

    ss << (enableCacheA ? kEnCacheA : kEnCacheR);
    if (enableCacheA) {
      ss << " || control_dis_enable_cache_a";
    }
  }

  enable_cache_with_condition = ss.str();

  if (is_link_to_brc) {
    return split_b;
  } else {
    return split_b && IsLinkToBrdcst(node);
  }
}

static bool IsNodeSplitB(const ascir::NodeView &node, const Tiler &tiler, std::string &enable_cache_with_condition,
                         bool is_ar, bool is_link_to_brc = false) {
  if (IsOps<Data>(node) || node->GetInDataNodesSize() == 0U) {
    return false;
  }

  if (IsOps<Load>(node)) {
    return IsLoadNodeSplitB(node, tiler, enable_cache_with_condition, is_ar, is_link_to_brc);
  }

  bool node_link_to_brc = IsLinkToBrdcst(std::dynamic_pointer_cast<ge::AscNode>(node));
  bool remove_pad_link_brc = IsRemovePadLinkBroadcast(std::dynamic_pointer_cast<ge::AscNode>(node));
  if (!node_link_to_brc && !remove_pad_link_brc) {
    return false;
  }
  for (const auto &in_node : node->GetInDataNodes()) {
    GE_ASSERT_NOTNULL(in_node, "Input of node %s[%s] is null", node->GetTypePtr(), node->GetNamePtr());
    GE_ASSERT_NOTNULL(std::dynamic_pointer_cast<ge::AscNode>(in_node));
    const auto &prev_node = std::dynamic_pointer_cast<ge::AscNode>(in_node);
    if (IsNodeSplitB(prev_node, tiler, enable_cache_with_condition, is_ar, true)) {
      return true;
    }
  }
  return false;
}

static void TraverseGraphForReduceNodes(ascir::NodeViewVisitorConst nodes, bool &is_graph_has_reduce_node,
                                        bool &is_ar) {
  for (auto node : nodes) {
    if (IsReduceOp(node)) {
      is_graph_has_reduce_node = true;
      ge::AscNodeOutputs node_outputs = node->outputs;
      if (!node_outputs().empty() && !node_outputs[0].attr.vectorized_strides.empty()) {
        is_ar = node_outputs[0].attr.vectorized_strides.back() == 0;
        return;
      }
    }
  }
  is_graph_has_reduce_node = false;
  return;
}

Status Loop::ConstructFromNodes(ascir::NodeViewVisitorConst nodes, const Tiler &tiler, TPipe &tpipe) {
  auto current_loop = this;
  std::vector<ascir::AxisId> current_axis;

  std::map<ascir::TensorId, ApiCall *> tensor_calls;
  map<ascir::BufId, ApiTensor *> buf_last_use;
  map<ascir::QueId, ApiTensor *> que_last_use;
  map<ascir::QueId, map<ascir::ReuseId, ApiTensor *>> que_last_share;
  TraverseGraphForReduceNodes(nodes, current_loop->is_graph_has_reduce_node, current_loop->is_ar);
  for (auto node : nodes) {
    // Loop enter or create
    GELOGI("node:%s, ComputeUnit:%u\r\n", node->GetNamePtr(), static_cast<uint32_t>(node->attr.api.unit));
    if (node->attr.api.unit != ge::ComputeUnit::kUnitNone) {
      auto node_axis = node->attr.sched.axis;
      auto node_loop_axis = node->attr.sched.loop_axis;
      int32_t loop_distance;
      GE_CHK_STATUS_RET(LoopAxisDistance(current_axis, node_axis, node_loop_axis, loop_distance),
                        "Codegen get loop axis distance failed");
      while (loop_distance != 0) {
        if (loop_distance > 0) {
          auto axis = node_axis[current_axis.size()];
          current_axis.push_back(axis);
          current_loop->AddLoop(new Loop(axis));
          current_loop = current_loop->bodys.back().loop;
        } else {
          current_axis.pop_back();
          current_loop = current_loop->parent;
        }

        GE_CHK_STATUS_RET(LoopAxisDistance(current_axis, node_axis, node_loop_axis, loop_distance),
                          "Codegen get loop axis distance failed");
      }
    }

    // Add call
    auto call = ApiCallFactory::Instance().Create(node->GetType());
    GE_CHK_BOOL_RET_STATUS_NOLOG(call != nullptr, ge::FAILED);
    call->api_attr.offset = Zero;
    GE_CHK_STATUS_RET(call->Init(node));
    current_loop->AddCall(call);
    call->enable_cache = IsNodeSplitB(node, tiler, call->enable_cache_with_condition, current_loop->is_ar);
    call->axis = current_loop->axis_id;
    call->depth = current_axis.size();
    if (node->GetType() == Load::Type) {
      node->attr.ir_attr->GetAttrValue("offset", call->api_attr.offset);
    }
    for (auto in : node->inputs()) {
      if (in == nullptr) {
        call->inputs.emplace_back(nullptr);
        continue;
      }

      auto in_call = tensor_calls.find(in->attr.mem.tensor_id);
      GE_CHK_BOOL_RET_STATUS(in_call != tensor_calls.end(), ge::FAILED,
                             "Codegen node[%s] no API call found for input tensor id[%ld]", node->GetNamePtr(),
                             in->attr.mem.tensor_id);

      auto in_index = ge::ascir::AscTensorUtils::Index(*in);
      auto in_tensor = &in_call->second->outputs[in_index];
      in_tensor->reads.push_back(call);
      call->inputs.emplace_back(in_tensor);
      GELOGI("node[%s] input tensor id[%ld] from call type[%s] outputs[%d], read by call type[%s]", node->GetNamePtr(),
             in->attr.mem.tensor_id, in_call->second->type.c_str(), in_index, call->type.c_str());
    }

    if (IsOps<Output>(node)) {
      continue;
    }
    for (auto out : node->outputs()) {
      tensor_calls.insert({out->attr.mem.tensor_id, call});

      auto out_index = ge::ascir::AscTensorUtils::Index(*out);
      if (out->attr.mem.alloc_type == ge::AllocType::kAllocTypeQueue) {
        GELOGI("Que[%ld] update last use call type[%s] output[%d]", out->attr.que.id, call->type.c_str(), out_index);
        GE_CHK_BOOL_RET_STATUS(out->attr.que.id != ge::kIdNone && out->attr.mem.reuse_id != ge::kIdNone, ge::FAILED,
                               "ConstructFromNodes tensor[%ld] que id[%ld] or reuse id[%ld] invalid",
                               call->outputs[out_index].id, out->attr.que.id, out->attr.mem.reuse_id);
        map<ascir::ReuseId, ApiTensor *> &last_share = que_last_share[out->attr.que.id];
        auto share_tensor = last_share.find(out->attr.mem.reuse_id);
        if (share_tensor != last_share.end()) {
          auto t_ptr = tpipe.GetTensor(out->attr.mem.tensor_id);
          auto t_share_prev_ptr = tpipe.GetTensor(share_tensor->second->id);
          GE_CHK_BOOL_RET_STATUS(t_ptr != nullptr, ge::FAILED, "Check[Param] t_ptr is nullptr");
          GE_CHK_BOOL_RET_STATUS(t_share_prev_ptr != nullptr, ge::FAILED, "Check[Param] t_share_prev_ptr is nullptr");
          auto &t = *t_ptr;
          auto &t_share_prev = *t_share_prev_ptr;
          t.share_pre_size = t_share_prev.size.name;
          share_tensor->second->share_next = &call->outputs[out_index];
          call->outputs[out_index].share_prev = share_tensor->second;
          GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] share with id[%ld]", out->attr.que.id, out->attr.mem.reuse_id,
                 call->outputs[out_index].id, share_tensor->second->id);
        }
        last_share[out->attr.mem.reuse_id] = &call->outputs[out_index];

        auto reused_tensor = que_last_use.find(out->attr.que.id);
        if (reused_tensor != que_last_use.end()) {
          if (reused_tensor->second->reuse_id != call->outputs[out_index].reuse_id) {
            reused_tensor->second->reuse_next = &call->outputs[out_index];
            call->outputs[out_index].reuse_from = reused_tensor->second;
            GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] reuse from tensor id[%ld] reuse id[%ld]", out->attr.que.id,
                   out->attr.mem.reuse_id, call->outputs[out_index].id, reused_tensor->second->id,
                   reused_tensor->second->reuse_id);
          } else {
            GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] share with last same que tensor", out->attr.que.id,
                   out->attr.mem.reuse_id, call->outputs[out_index].id, reused_tensor->second->id);
          }
        }
        que_last_use[out->attr.que.id] = &call->outputs[out_index];
      } else if (out->attr.mem.alloc_type == ge::AllocType::kAllocTypeBuffer) {
        GELOGI("Buf[%ld] update last use call type[%s] output[%d]", out->attr.buf.id, call->type.c_str(), out_index);
        auto reused_tensor = buf_last_use.find(out->attr.buf.id);
        if (reused_tensor != buf_last_use.end()) {
          reused_tensor->second->reuse_next = &call->outputs[out_index];
          call->outputs[out_index].reuse_from = reused_tensor->second;
          GELOGI("Buf[%ld] tensor id[%ld] reuse from tensor id[%ld]", out->attr.buf.id, call->outputs[out_index].id,
                 reused_tensor->second->id);
        }
        buf_last_use[out->attr.buf.id] = &call->outputs[out_index];
      }
    }
  }
  return ge::SUCCESS;
}

void Loop::Destruct() {
  for (auto body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      body.loop->Destruct();
      delete body.loop;
    } else if (body.type == LoopType::CALL) {
      delete body.call;
    }
  }
}

void Loop::CollectTensorCrossLoop(std::map<ascir::AxisId, std::vector<ApiCall *>> &api_calls) {
  if (this->bodys.size() <= 1) {
    return;
  }
  for (auto body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      for (auto inner_body : body.loop->bodys) {
        if (inner_body.type != LoopType::CALL) {
          inner_body.loop->CollectTensorCrossLoop(api_calls);
          continue;
        }
        ascir::AxisId target_axis;
        bool flag = inner_body.call->IsReadOutersideWrite(target_axis);
        if (flag) {
          api_calls[target_axis].emplace_back(inner_body.call);
        }
      }
    }
  }
  return;
}

bool Loop::IsFindInUsedCalls(const ApiCall *call) const {
  if (parent == nullptr) {
    return false;
  }
  if (parent->used_calls.count(call) > 0) {
    return true;
  }
  return parent->IsFindInUsedCalls(call);
}

bool Loop::IsNumericReduction(std::string reduce_type) const {
  return ((reduce_type == Sum::Type) || (reduce_type == Mean::Type) || (reduce_type == Prod::Type));
}

bool Loop::IsBodyContainLoop() const {
  size_t loop_count = 0;
  for (auto &body : bodys) {
    if (body.type == LoopType::LOOP) {
      loop_count++;
    }
  }
  return loop_count != 0;
}

static const bool IsReduceDoubleTile(const Tiler &tiler, const TPipe &tpipe, bool has_reduce_node) {
  size_t tile_inner_size = 0;
  for (const auto &tensor : tpipe.tensors) {
    size_t tile_inner_size = 0;
    for (auto axis_id : tensor.second.vectorized_axis) {
      auto &axis = tpipe.tiler.GetAxis(axis_id);
      if (axis.type == ascir::Axis::Type::kAxisTypeTileInner) {
        tile_inner_size += 1;
      }
    }
    if (tile_inner_size < kDoubleAxisSize) {
      continue;
    }
    return has_reduce_node;
  }
  return false;
}

Status Loop::GenerateBody(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                          std::stringstream &ss, bool api_call_mask = false) {
  bool need_collect = this->bodys.size() > 1;
  std::map<ascir::AxisId, std::vector<ApiCall *>> api_calls_cross_loop;
  if (need_collect) {
    CollectTensorCrossLoop(api_calls_cross_loop);
  }
  auto target_calls = api_calls_cross_loop[this->axis_id];

  for (const auto &body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      for (auto call : target_calls) {
        GE_CHK_STATUS_RET(call->AllocOutputs(tpipe, ss), "Codegen alloc outputs failed");
        used_calls.insert(call);
      }
      GE_CHK_STATUS_RET(body.loop->GenerateLoop(tiler, tpipe, current_axis, ss), "Generate loop for body failed");
      for (auto call : target_calls) {
        GE_CHK_BOOL_RET_STATUS(call->SyncOutputs(tpipe, ss), ge::FAILED, "Func SyncOutputs return false");
      }
      used_calls.clear();
    } else {
      if (body.call->unit == ge::ComputeUnit::kUnitNone) {
        continue;
      }
      GE_CHK_BOOL_RET_STATUS(body.call->WaitInputs(tpipe, ss), ge::FAILED, "Func WaitInputs return false");
      if (!IsFindInUsedCalls(body.call)) {
        GE_CHK_STATUS_RET(body.call->AllocOutputs(tpipe, ss), "Codegen alloc outputs failed");
      }

      std::string call;
      
      if (this->axis_id != ge::kIdNone) {
        auto axis = tiler.GetAxis(this->axis_id);
        bool is_enable_cache = axis.is_split_b && body.call->enable_cache;
        bool is_double_tile = IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node) &&
                              current_axis.size() > kDoubleTileAxisSize;
        if (is_enable_cache && is_double_tile) {
          ss << "if (" << body.call->enable_cache_with_condition << ") {" << std::endl;
        } else if (is_enable_cache && !this->is_graph_has_reduce_node) {
          ss << "if (" << kEnCache << ") {" << std::endl;
        }
      }
      if (!(IsNumericReduction(body.call->type) && api_call_mask)) {
        GE_CHK_STATUS_RET(body.call->Generate(tpipe, current_axis, call), "Codegen generate call failed");
        ss << call;
      }
      if (this->axis_id != ge::kIdNone) {
        auto axis = tiler.GetAxis(this->axis_id);
        bool is_enable_cache = axis.is_split_b && body.call->enable_cache;
        bool is_double_tile = IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node) &&
                              current_axis.size() > kDoubleTileAxisSize;
        if (is_enable_cache && (is_double_tile || !this->is_graph_has_reduce_node)) {
          ss << "}" << std::endl;
        }
      }

      if (!IsFindInUsedCalls(body.call)) {
        GE_CHK_BOOL_RET_STATUS(body.call->SyncOutputs(tpipe, ss), ge::FAILED, "Func SyncOutputs return false");
      }
      GE_CHK_BOOL_RET_STATUS(body.call->FreeInputs(tpipe, ss), ge::FAILED, "Func FreeInputs return false");
      GE_CHK_BOOL_RET_STATUS(body.call->FreeUnusedOutputs(tpipe, ss), ge::FAILED,
                             "Func FreeUnusedOutputs return false");
      ss << std::endl;
    }
  }

  return ge::SUCCESS;
}

std::string Loop::GetReduceType() const {
  std::vector<std::string> reduce_map = {Max::Type, Sum::Type, Min::Type, Mean::Type, Prod::Type};
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL) {
      for (size_t i = 0; i < reduce_map.size(); ++i) {
        if (reduce_map[i] == body.call->type) {
          return reduce_map[i];
        }
      }
    }
  }
  GELOGI("No Reduce type found");
  return "";
}

std::string Loop::GetReduceOpFunc(const TPipe &tpipe) const {
  (void)tpipe;
  std::map<std::string, std::string> reduce_map = {
      {Max::Type, "Max"}, {Sum::Type, "Add"}, {Min::Type, "Min"}, {Mean::Type, "Add"}, {Prod::Type, "Mul"}};
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL) {
      auto it = reduce_map.find(body.call->type);
      if (it != reduce_map.end()) {
        return it->second;
      }
    }
  }
  GELOGI("No Reduce op func found");
  return "";
}

bool Loop::IsReduceAxisNeedDivideSum(const TPipe &tpipe) const {
  (void)tpipe;
  auto reduce_type = GetReduceType();
  return false;
}

/* 获取reduce api的输入/输出tensor */
const Tensor &Loop::GetReduceApiTensor(const TPipe &tpipe, bool is_input) const {
  for (auto it = this->bodys.rbegin(); it != this->bodys.rend(); ++it) {
    if (it->type != LoopType::CALL) {
      continue;
    }
    if (is_input) {
      auto in_tensor_ptr = tpipe.GetTensor(it->call->inputs[0]->id);
      return *in_tensor_ptr;
    }
    auto out_tensor_ptr = tpipe.GetTensor(it->call->outputs[0].id);
    return *out_tensor_ptr;
  }
  throw std::runtime_error("No valid tensor found.");
}

Status Loop::GenNumericReduceCall(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                                  std::stringstream &ss, bool is_tail_block) {
  (void)tiler;
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL) {
      if (body.call->unit == ge::ComputeUnit::kUnitNone) {
        continue;
      }
      std::string call;
      if (IsNumericReduction(body.call->type)) {
        body.call->api_attr.isNumericReduce = true;
        body.call->api_attr.isTailBlock = is_tail_block;
        GE_CHK_STATUS_RET(body.call->Generate(tpipe, current_axis, call), "Codegen generate call failed");
        ss << call << std::endl;
      }
    }
  }

  return ge::SUCCESS;
}

uint32_t Loop::GetReducePattern() {
  std::map<std::string, int> reduce_pattern_map = {
      {"Sum", ReduceOpType::kSum}, {"Prod", ReduceOpType::kProd}, {"Mean", ReduceOpType::kMean}};
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL) {
      auto it = reduce_pattern_map.find(body.call->type);
      if (it != reduce_pattern_map.end()) {
        return it->second;
      }
    }
  }
  GELOGI("No Reduce Pattern found");
  return 0;
}

void CreateInnerLoopSizeAndActualSize(const TPipe &tpipe, const Tiler &tiler, const Axis &axis, std::stringstream &ss) {
  if (axis.from.size() == 1) {
    ss << tiler.GenInnerLoopSizeAndActualSize(axis.split_pair_other_id, axis.id, false);
    return;
  }

  ascir::AxisId inner_id = -1;
  ascir::AxisId outer_id = -1;
  for (size_t i = 0; i < axis.from.size(); i++) {
    auto current_axis = tiler.GetAxis(axis.from[i]);
    if (IsOuter(current_axis) &&
        tiler.GetAxis(current_axis.split_pair_other_id).type == Axis::Type::kAxisTypeBlockInner) {
      outer_id = current_axis.id;
      inner_id = current_axis.split_pair_other_id;
      break;
    }
  }
  ss << tiler.GenInnerLoopSizeAndActualSize(inner_id, outer_id, false);
  std::set<ascir::AxisId> vectorized_axis;
  for (const auto &tensor : tpipe.tensors) {
    for (auto axis_id : tensor.second.vectorized_axis) {
      int count = 0;
      for (auto &from : axis.from) {
        if (tiler.HasSameOriginAxis(axis_id, from)) {
          count++;
        }
      }
      if (vectorized_axis.find(axis_id) == vectorized_axis.end() &&
          (count != 0 && !tiler.HasSameOriginAxis(axis_id, inner_id))) {
        ss << tpipe.tiler.GenInnerLoopSizeAndActualSize(axis_id, axis.id, false);
        vectorized_axis.insert(axis_id);
      }
    }
  }
}

Status Loop::GenerateLoop(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                          std::stringstream &ss) {
  if (this->axis_id == ge::kIdNone) {
    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss),
                      "Codegen generate body failed when axis id is none");
    return ge::SUCCESS;
  }

  const auto &axis = tiler.GetAxis(this->axis_id);
  current_axis.push_back(this->axis_id);

  if (axis.type == Axis::Type::kAxisTypeBlockOuter) {
    CreateInnerLoopSizeAndActualSize(tpipe, tiler, axis, ss);
    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss),
                      "Codegen generate body failed when axis type is block outer");
  } else {
    std::string reduce_dim_a = "reduce_dim_a";
    if (GetReduceType() == "Mean") {
      ss << "uint32_t " << reduce_dim_a << ";" << std::endl;
    }

    if (axis.type != Axis::Type::kAxisTypeBlockInner && this->is_graph_has_reduce_node) {
      ss << "bool control_dis_enable_cache_a = true;" << std::endl;
      ss << "if ( " << axis.loop_size.Str() << " == 1) {" << std::endl;
      ss << "control_dis_enable_cache_a = false;" << std::endl;
      ss << "}" << std::endl;
    }

    ss << "for (" << axis.AsArg() << " = 0; " << axis << " < " << axis.loop_size.Str() << "; " << axis << "++) "
       << "{" << std::endl;
    ss << tiler.CalcFromAxis(axis.id);
    GenerateEnCacheCondition(tiler, tpipe, axis, ss, false);

    std::set<ascir::AxisId> vectorized_axis;
    for (const auto &tensor : tpipe.tensors) {
      for (auto axis_id : tensor.second.vectorized_axis) {
        if (vectorized_axis.find(axis_id) == vectorized_axis.end()) {
          ss << tpipe.tiler.GenInnerLoopSizeAndActualSize(axis_id, this->axis_id, false);
          vectorized_axis.insert(axis_id);
        }
      }
    }

    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss),
                      "Codegen generate body failed for normal loop");
    ss << "}" << std::endl;
    if (IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node) && GetReduceType() == "Mean") {
      auto reduce_dst_tensor = GetReduceApiTensor(tpipe, false);
      std::string dtype_name;
      Tensor::DtypeName(reduce_dst_tensor.dtype, dtype_name);
      std::set<ascir::AxisId> r_from_axis;
      for (size_t i = 0; i < reduce_dst_tensor.axis_strides.size(); i++) {
        if (reduce_dst_tensor.axis_strides[i] == 0) {  // 如果目标张量的轴步长为0
          auto axis_id = reduce_dst_tensor.axis[i];    // 获取当前轴ID
          // 定义递归函数用于收集原始轴
          std::function<void(int)> collect_original_axes = [&](int current_axis_id) {
            auto axis = tiler.GetAxis(current_axis_id);  // 获取当前轴对象
            if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
              r_from_axis.insert(current_axis_id);  // 如果是原始轴则加入集合
            } else {
              // 否则递归处理所有来源轴
              for (auto from_axis_id : axis.from) {
                collect_original_axes(from_axis_id);
              }
            }
          };
          collect_original_axes(axis_id);  // 从当前轴开始递归收集
        }
      }
      ss << "const float dimr_recip = 1.0f / (";
      uint32_t count = 0;
      for (auto axis_id : r_from_axis) {
        if (count == 0) {
          ss << tiler.AxisSize(axis_id);
          count++;
        } else {
          ss << " * " << tiler.AxisSize(axis_id);
        }
      }
      ss << ");" << std::endl;
      ss << "Muls(" << reduce_dst_tensor << ", " << reduce_dst_tensor << ", " << "dimr_recip, "
         << KernelUtils::SizeAlign() << "(" << reduce_dim_a << ", 32 / sizeof(" << dtype_name << ")));" << std::endl;
    }
  }

  current_axis.pop_back();
  return ge::SUCCESS;
}

static const Axis &GetTileOutAxis(const Tiler &tiler, const Axis &axis) {
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
      return cur_axis;
    }
  }
  return axis;
}

static const Axis &GetTileOutAxisAnother(const Tiler &tiler, const Axis &axis) {
  int32_t count = 0;
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
      count++;
    }

    if (count > 1) {
      return cur_axis;
    }
  }
  return axis;
}

void Loop::GenerateEnCacheCondition(const Tiler &tiler, const TPipe &tpipe, const Axis &axis, std::stringstream &ss,
                                    bool is_need_divide_sum, bool is_redefine_var) const {
  (void)tpipe;
  if (!axis.is_split_b) {
    return;
  }
  ge::Expression block_in_size = Zero;
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeBlockInner) {
      block_in_size = ge::Symbol(cur_axis.axis_size.name.c_str());
      break;
    }
  }
  Axis tile_out_axis = GetTileOutAxis(tiler, axis);
  bool is_double_tile = IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node);
  bool is_cache_valid = this->IsBodyContainLoop() || axis.type == ascir::Axis::Type::kAxisTypeTileOuter ||
                        axis.type == ascir::Axis::Type::kAxisTypeMerged;
  if (is_double_tile && is_cache_valid) {
    Axis thile_out_axis_another = GetTileOutAxisAnother(tiler, axis);
    for (auto body : this->bodys) {
      if (body.type == LoopType::LOOP) {
        ss << "bool " << kEnCacheA << " = (" << axis << " < 1) || ((" << tiler.block_dim << " * "
           << block_in_size.Str().get() << " + " << axis << ") % " << tile_out_axis.loop_size << " < 1);" << std::endl;
        break;
      }

      if (body.call->unit == ge::ComputeUnit::kUnitNone || !body.call->enable_cache) {
        continue;
      }

      if (is_need_divide_sum) {
        std::stringstream ss1;
        ss1 << kEnCacheR << " = (" << " prev_index == -1) || (" << axis << " / " << thile_out_axis_another.loop_size
            << " != prev_index / " << thile_out_axis_another.loop_size << ") || (is_last_inner_block_tail);"
            << std::endl;
        ss1 << "prev_index = " << axis << ";" << std::endl;
        std::string ss2 = ss1.str();
        if (is_redefine_var) {
          ss << ss2;
        } else {
          ss << "bool " << ss2;
        }
      } else {
        ss << "bool " << kEnCacheR << " = (" << axis << " < 1) || ((" << axis << ") % "
           << thile_out_axis_another.loop_size << " < 1);" << std::endl;
      }
      break;
    }
  } else {
    for (auto body : this->bodys) {
      if (body.type != LoopType::CALL || body.call->unit == ge::ComputeUnit::kUnitNone || !body.call->enable_cache) {
        continue;
      }
      ss << "bool " << kEnCache << " = (" << axis << " < 1) || ((" << tiler.block_dim << " * "
         << block_in_size.Str().get() << " + " << axis << ") % " << tile_out_axis.loop_size << " < 1);" << std::endl;
      break;
    }
  }
}

Status Loop::Generate(const Tiler &tiler, const TPipe &tpipe, std::string &result) {
  std::vector<ascir::AxisId> current_axis;
  stringstream ss;
  GE_CHK_STATUS_RET(this->GenerateLoop(tiler, tpipe, current_axis, ss), "Generate loop failed");
  result = ss.str();
  return ge::SUCCESS;
}

Kernel::Kernel(const std::string &kernel_name)
    : workspace_arg("workspace"),
      name(kernel_name),
      tiler(kernel_name + "TilingData", "t"),
      tpipe("tpipe", this->tiler),
      root_loop(ge::kIdNone) {}

Kernel::~Kernel() {
  root_loop.Destruct();
}

std::string Kernel::TilingKeyFuncDeclare(const std::string &impl_graph_name, const std::string &tiling_data) const {
  const char *flags[] = {"inline", "__aicore__"};
  const char *return_type = "void";

  std::stringstream ss;
  for (auto flag : flags) {
    ss << flag << " ";
  }
  ss << return_type << " ";
  ss << CamelToLowerSneak(impl_graph_name) << "(";
  for (auto &input : this->inputs) {
    ss << input.AsArg() << ", ";
  }
  for (auto &output : this->outputs) {
    ss << output.AsArg() << ", ";
  }
  ss << this->workspace_arg.AsArg() << ", ";
  ss << tiling_data << " t";
  ss << ")";
  return ss.str();
}

Status Kernel::GlobalTensorInit(std::string &result) const {
  std::stringstream ss;
  for (std::size_t i = 0; i < this->inputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->input_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(ge::FAILED, "Codegen input tensor id[%ld] not found", this->input_tensors[i]);
      return ge::FAILED;
    }

    ss << tensor->second.Define() << std::endl;
    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->inputs[i], "", local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
  }

  for (std::size_t i = 0; i < this->outputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->output_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(ge::FAILED, "Codegen output tensor id[%ld] not found", this->output_tensors[i]);
      return ge::FAILED;
    }

    ss << tensor->second.Define() << std::endl;
    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->outputs[i], "", local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
  }

  for (std::size_t i = 0; i < this->constant_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->constant_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(ge::FAILED, "Codegen concat tensor id[%ld] not found", this->constant_tensors[i]);
      return ge::FAILED;
    }
    GELOGI("const_value_expr: %s", tensor->second.const_value_expr.Str().get());

    string const_value = tensor->second.const_value_expr == 0 ? tensor->second.const_value
                                                              : tiler.Size(tensor->second.const_value_expr, true);
    ss << tensor->second.DefineConst(const_value.c_str()) << std::endl;
    GELOGI("Define ss value: %s", ss.str().c_str());
  }

  for (std::size_t i = 0; i < this->ub_scalar_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->ub_scalar_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen ub_scalar tensor id[%ld] not found",
                   this->ub_scalar_tensors[i]);

    std::string def_ub_scalar;
    GE_CHK_STATUS_RET(tensor->second.DefineUbScalar(def_ub_scalar));
    ss << def_ub_scalar;
    GELOGI("Define ub_scalar var:", def_ub_scalar.c_str());
  }

  std::stringstream offset_ss;
  offset_ss << "0";
  auto it_ws_tensors = this->workspace_tensors.begin();
  for (size_t i = 0UL; i < this->workspaces.size(); i++) {
    GELOGI("Define workspace tensor id: %ld", it_ws_tensors->first);
    auto tensor = this->tpipe.tensors.find(it_ws_tensors->first);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(ge::FAILED, "Codegen workspace tensor id[%ld] not found", it_ws_tensors->first);
      return ge::FAILED;
    }

    ss << tensor->second.Define() << std::endl;
    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->workspaces[i], offset_ss.str(), local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
    offset_ss << " + " << "(" << this->tiler.Size(it_ws_tensors->second) << ")";
    it_ws_tensors++;
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status Kernel::LocalTensorQueBufAlloc(std::string &result, const ascir::ImplGraph &graph) const {
  stringstream ss;
  std::string tmp;

  ss << this->tpipe.Define() << std::endl;
  ss << std::endl;

  ss << this->tpipe.TmpBufAlloc(graph) << std::endl;
  ss << std::endl;

  GE_CHK_STATUS_RET(this->tpipe.LocalTensorQueBufAlloc(tmp), "Codegen alloc local tensor que buf failed");
  ss << tmp;

  ss << std::endl;

  result = ss.str();
  return ge::SUCCESS;
}

static bool IsWorkspaceTensor(ascir::TensorView &output) {
  for (auto &peer_input : output.anchor.GetPeerInDataAnchors()) {
    auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
    if (IsOps<Workspace>(next_node)) {
      return true;
    }
  }

  return false;
}

Status Kernel::ParseWorkspaceTensor(const ascir::TensorAttr *tensor,
                                    const ascir::FusedScheduledResult &fused_schedule_result,
                                    std::set<int64_t> &output_indices,
                                    const std::unordered_map<ascir::TensorId, size_t> &output_tensorid_to_index,
                                    const std::map<size_t, std::string> output_index_to_name) {
  if (this->tpipe.tensors.find(tensor->attr.mem.tensor_id) == this->tpipe.tensors.cend()) {
    GE_CHK_STATUS_RET(this->tpipe.AddTensor(*tensor, "workspace"), "Codegen add tensor failed");
  }
  // workspace 复用 output节点场景需要将该节点添加到该kernel中 用于声明kernel函数入参及变量
  if (output_tensorid_to_index.find(tensor->attr.mem.tensor_id) != output_tensorid_to_index.cend()) {
    int64_t index;
    const auto &out_node = fused_schedule_result.output_nodes[output_tensorid_to_index.at(tensor->attr.mem.tensor_id)];
    GE_CHK_GRAPH_STATUS_RET(out_node->attr.ir_attr->GetAttrValue("index", index),
                            "Failed to get Workspace reuse Output index, node = %s", out_node->GetNamePtr());
    GE_ASSERT_TRUE(index >= 0, "invalid Workspace reuse Output index, node = %s, index = %ld", out_node->GetNamePtr(),
                   index);
    GE_ASSERT_TRUE(output_index_to_name.find(index) != output_index_to_name.cend(),
                   "Get workspace reuse output name failed.");
    const auto &output_name = output_index_to_name.at(index);
    GE_ASSERT_TRUE(!output_name.empty(), "Failed to get workspace reuse arg name, output_node = %s, index = %ld",
                   out_node->GetNamePtr(), index);
    if (output_indices.emplace(index).second) {
      this->outputs.emplace_back(GM_ADDR(GenValidName(output_name)));
      this->output_tensors.emplace_back(out_node->inputs[0].attr.mem.tensor_id);
    }
  }
  return ge::SUCCESS;
}

bool Kernel::ProcessRequiredInput(const ge::AscNodePtr &node, size_t index, size_t count,
                                  std::vector<ge::DataType> &input_dtypes) const {
  GE_ASSERT_EQ(count, 1U);
  GE_ASSERT_TRUE(static_cast<uint32_t>(index) < node->inputs.Size());
  const auto &tensor = node->inputs[index];
  input_dtypes.push_back(tensor.attr.dtype);
  return true;
}

bool Kernel::ProcessDynamicInput(const ge::AscNodePtr &node, size_t index, size_t count,
                                 std::vector<ge::DataType> &input_dtypes) const {
  std::set<ge::DataType> unique_dtypes;
  for (size_t i = index; i < index + count; ++i) {
    GE_ASSERT_TRUE(static_cast<uint32_t>(i) < node->inputs.Size());
    unique_dtypes.insert(node->inputs[i].attr.dtype);
  }
  GE_ASSERT_TRUE(unique_dtypes.size() == 1U, "%s dynamic_input should have uniform dtypes", node->GetOpDesc()->GetNamePtr());
  input_dtypes.push_back(*unique_dtypes.begin());
  return true;
}

bool Kernel::CollectInputDtypesForOutput(const ascir::NodeView &node, std::vector<ge::DataType> &input_dtypes) const {
  std::set<ge::DataType> unique_dtypes;
  for (const auto input : node->inputs()) {
    unique_dtypes.insert(input->attr.dtype);
  }
  GE_ASSERT_TRUE(unique_dtypes.size() == 1U, "%s %s should have uniform dtypes", node->GetNamePtr(), node->GetTypePtr());
  input_dtypes.push_back(*unique_dtypes.begin());
  return true;
}

bool Kernel::CollectInputDtypesForWorkspace(const ascir::NodeView &node, std::vector<ge::DataType> &input_dtypes) const {
  std::set<ge::DataType> unique_dtypes;
  if (node->inputs().size() != 0) {
    for (const auto input : node->inputs()) {
      unique_dtypes.insert(input->attr.dtype);
    }
  } else {
    unique_dtypes.insert(node->outputs()[0]->attr.dtype);
  }
  
  GE_ASSERT_TRUE(unique_dtypes.size() == 1U, "%s %s should have uniform dtypes", node->GetNamePtr(), node->GetTypePtr());
  input_dtypes.push_back(*unique_dtypes.begin());
  return true;
}

bool Kernel::CollectInputDtypes(const ascir::NodeView &node, std::vector<ge::DataType> &input_dtypes) const {
  if (node->GetType() == ge::ascir_op::Output::Type) {
    // Output因为前面做了一个可变ir的操作，即ir是必选输入，但是实际行为支持是动态输入或者必选两种，因此特殊处理一下
    return CollectInputDtypesForOutput(node, input_dtypes);
  }
  if (node->GetType() == ge::ascir_op::Workspace::Type) {
    // Workspace连接两张子图时，后一张子图的输入是没有显示指定的，因此输入数据的类型按照输出数据类型特殊处理一下
    return CollectInputDtypesForWorkspace(node, input_dtypes);
  }
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc, "op_desc is nullptr!");

  const auto &ir_inputs = op_desc->GetIrInputs();
  std::map<size_t, std::pair<size_t, size_t>> ir_input_2_range;
  GE_ASSERT_GRAPH_SUCCESS(ge::OpDescUtils::GetIrInputRawDescRange(op_desc, ir_input_2_range),
                          "op %s %s has invalid ir desc", op_desc->GetNamePtr(), op_desc->GetTypePtr());

  size_t index = 0;
  for (size_t ir_input_index = 0; ir_input_index < ir_inputs.size(); ++ir_input_index) {
    const auto &range_iter = ir_input_2_range.find(ir_input_index);
    GE_ASSERT_TRUE(range_iter != ir_input_2_range.end(), "Invalid ir_input_index: %zu", ir_input_index);

    const auto &start_and_count = range_iter->second;
    const auto count = start_and_count.second;
    const auto &ir_input_type = ir_inputs[ir_input_index].second;

    switch (ir_input_type) {
      case ge::IrInputType::kIrInputRequired:
        GE_ASSERT_TRUE(ProcessRequiredInput(node, index, count, input_dtypes), "ProcessRequiredInput failed, node = %s",
                       node->GetNamePtr());
        break;
      case ge::IrInputType::kIrInputDynamic:
        GE_ASSERT_TRUE(ProcessDynamicInput(node, index, count, input_dtypes), "ProcessDynamicInput failed, node = %s",
                       node->GetNamePtr());
        break;
      default:
        GELOGE(ge::FAILED, "%s %s unsupported input type %ld at ir index %zu", op_desc->GetNamePtr(),
               op_desc->GetTypePtr(), static_cast<int64_t>(ir_input_type), ir_input_index);
        return false;
    }
    index += count;
  }
  return true;
}

bool Kernel::CollectOutputDtypes(const ascir::NodeView &node, std::vector<ge::DataType> &output_dtypes) const {
  // 由于目前schedule在某些场景下会丢失Output节点输出tensor的数据类型，这里暂时按照输入tensor的数据类型收集，schedule解决后删除.
  if (node->GetType() == ge::ascir_op::Output::Type) {
    output_dtypes.emplace_back(node->inputs()[0]->attr.dtype);
    return true;
  }
  for (auto output : node->outputs()) {
    if (output->attr.dtype == ge::DT_UNDEFINED) {
      return true;
    }
    output_dtypes.emplace_back(output->attr.dtype);
  }
  return true;
}

Status Kernel::IsDataTypeSupported(const ascir::ImplGraph &graph) const {
  std::set<string> ignore_node_type = {"Ge", "Eq", "Ne", "Gt", "Le", "Broadcast", "Nop", "Sign", "LogicalNot",
                                       "LogicalOr", "LogicalAnd", "Concat", "Select", "Where", "Ub2ub", "BitwiseAnd"};
  for (const auto &node : graph.GetAllNodes()) {
    std::vector<ge::DataType> input_dtypes;
    std::vector<ge::DataType> output_dtypes;
    GE_ASSERT_TRUE(CollectInputDtypes(node, input_dtypes), "Collect input dtypes failed, node = %s",
                   node->GetNamePtr());
    GE_ASSERT_TRUE(CollectOutputDtypes(node, output_dtypes), "Collect output dtypes failed, node = %s",
                   node->GetNamePtr());
    // 一些api暂不支持int64输入，但是有一些存量st，因此临时屏蔽这些api的int64类型检测，ascir支持后放开.
    if (ignore_node_type.find(node->GetType()) != ignore_node_type.end() &&
        std::find(input_dtypes.begin(), input_dtypes.end(), ge::DT_INT64) != input_dtypes.end()) {
      continue;
    }
    if (ge::ascir::CommonInferDtype(node->GetType(), input_dtypes, output_dtypes)) {
      GELOGE(ge::FAILED, "ASCIR(%s) not support dtypes(input dtype:%s, output dtype:%s), node:%s", node->GetType(),
             VectorToStr(input_dtypes).c_str(), VectorToStr(output_dtypes).c_str(), node->GetNamePtr());
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

Status Kernel::ParseGraph(const ascir::ImplGraph &graph, const ascir::FusedScheduledResult &fused_schedule_result,
                          Kernel &kernel) {
  // Parse kernel input output
  std::map<size_t, std::string> input_index_to_name;
  std::map<size_t, std::string> output_index_to_name;
  std::unordered_map<ascir::TensorId, size_t> output_tensorid_to_index;
  if (kernel.IsDataTypeSupported(graph)) {
    return ge::FAILED;
  }
  for (size_t i = 0U; i < fused_schedule_result.input_nodes.size(); ++i) {
    const auto &input = fused_schedule_result.input_nodes[i];
    GE_ASSERT_TRUE(IsOps<Data>(input), "Codegen unsupported input[%s] type[%s]", input->GetName().c_str(),
                   input->GetType().c_str());
    const auto &normalized_name = GenValidName(input->GetName());
    kernel.input_name_to_index_[normalized_name] = i;
    input_index_to_name[i] = normalized_name;
    GELOGD("input_index = %zu, input_name = %s", i, normalized_name.c_str());
  }
  for (size_t i = 0U; i < fused_schedule_result.output_nodes.size(); ++i) {
    const auto &output = fused_schedule_result.output_nodes[i];
    const auto &normalized_name = GenValidName(output->GetName());
    kernel.output_name_to_index_[normalized_name] = i;
    output_index_to_name[i] = output->GetName();
    output_tensorid_to_index[output->inputs[0].attr.mem.tensor_id] = i;
    GELOGD("output_index = %zu, output_name = %s", i, normalized_name.c_str());
  }
  std::set<int64_t> input_indices;
  std::set<int64_t> output_indices;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsOps<Data>(node)) {
      int64_t index;
      GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Failed to get Data index, node = %s",
                              node->GetNamePtr());
      GE_ASSERT_TRUE(index >= 0, "invalid Data index, node = %s, index = %ld", node->GetNamePtr(), index);
      const auto &input_name = input_index_to_name[index];
      GE_ASSERT_TRUE(!input_name.empty(), "Failed to get arg name, input_node = %s, index = %ld", node->GetNamePtr(),
                     index);
      if (input_indices.emplace(index).second) {
        kernel.inputs.emplace_back(GenValidName(input_name));
        kernel.input_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
      }
      continue;
    }
    if (IsOps<Output>(node)) {
      int64_t index;
      GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Failed to get Data index, node = %s",
                              node->GetNamePtr());
      GE_ASSERT_TRUE(index >= 0, "invalid Data index, node = %s, index = %ld", node->GetNamePtr(), index);
      const auto &output_name = output_index_to_name[index];
      GE_ASSERT_TRUE(!output_name.empty(), "Failed to get arg name, output_node = %s, index = %ld", node->GetNamePtr(),
                     index);
      if (output_indices.emplace(index).second) {
        kernel.outputs.emplace_back(GM_ADDR(GenValidName(output_name)));
        kernel.output_tensors.emplace_back(node->inputs[0].attr.mem.tensor_id);
      }
      continue;
    }
  }
  for (auto workspace : fused_schedule_result.workspace_nodes) {
    GE_ASSERT_NOTNULL(workspace, "fused_schedule_result workspace node is null");
    auto ws_size = CalculateOneWorkspaceSize(workspace);
    ascir::TensorId t_id = workspace->outputs[0].attr.mem.tensor_id;
    GELOGI("Process workspace tensor id: %ld", t_id);
    if (kernel.workspace_tensors.find(t_id) != kernel.workspace_tensors.end()) {
      kernel.workspace_tensors[t_id] = ge::sym::Max(kernel.workspace_tensors[t_id], ws_size);
    } else {
      kernel.workspaces.emplace_back(GM_ADDR("workspace"));
      kernel.workspace_tensors[t_id] = ws_size;
    }
  }

  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Scalar>(node) || IsOps<IndexExpr>(node)) {
      kernel.constant_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
    }
  }

  // Parse for tiler
  for (auto axis : graph.GetAllAxis()) {
    GE_CHK_STATUS_RET(kernel.tiler.AddAxis(*axis), "Codegen add axis failed");
  }
  kernel.tiler.AddAxisSplitBAttr();

  for (auto size : graph.GetAllSizeVar()) {
    kernel.tiler.AddSizeVar(*size);
  }

  kernel.tpipe.ParseQueBindings(graph);
  // Parse for tpipe
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Output>(node) || IsOps<Data>(node)) {
      continue;
    }

    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto output_index = ge::ascir::AscTensorUtils::Index(*output);
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);
      if (IsOps<Scalar>(node)) {
        std::string const_value;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("value", const_value) != ge::GRAPH_SUCCESS) {
          GELOGE(ge::FAILED, "GetAttrValue const value faild");
          return ge::FAILED;
        }
        GELOGI("const value %s", const_value.c_str());
        // 不要将const_value放在参数第二个位置，会导致overload出现歧义
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(const_value, *output, tensor_name), "Codegen add tensor failed");
      } else if (IsOps<IndexExpr>(node)) {
        int64_t size_id = 0;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("expr", size_id) != ge::GRAPH_SUCCESS) {
          GELOGE(ge::FAILED, "GetAttrValue index expr faild, size_id = %lld", size_id);
          return ge::FAILED;
        }
        GELOGI("size_id = %lld", size_id);
        // todo index在Expression上是指什么？  暂时按照AddSizeVar顺序
        auto all_sizevar = graph.GetAllSizeVar();
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, all_sizevar.at(size_id)->expr, tensor_name),
                          "Codegen add tensor failed");
      } else if (IsOps<Workspace>(node)) {
        GE_CHK_STATUS_RET(kernel.ParseWorkspaceTensor(output, fused_schedule_result, output_indices,
                                                      output_tensorid_to_index, output_index_to_name),
                          "Codegen parse workspace tensor failed");
        kernel.has_workspace_node = true;
      } else if (IsOps<Store>(node)) {
        // 1. 多个Store节点写同一个Output的不同offset场景
        // 2. 多个schedule group之间通过workspace承接输出
        if (kernel.tpipe.tensors.find(output->attr.mem.tensor_id) == kernel.tpipe.tensors.cend()) {
          GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, tensor_name), "Codegen add tensor failed");
        }
      } else {
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, tensor_name), "Codegen add tensor failed");
        GE_CHK_STATUS_RET(kernel.ParseOptimizeInfo(node, output->attr.mem.tensor_id));
      }
    }
  }

  for (auto node : fused_schedule_result.input_nodes) {
    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(ge::ascir::AscTensorUtils::Index(*output));
      kernel.tpipe.AddTensor(*output, tensor_name);
    }
  }

  for (auto node : fused_schedule_result.workspace_nodes) {
    GE_ASSERT_TRUE(IsOps<Workspace>(node), "fused_schedule_result node[%s] is not workspace", node->GetName().c_str());
    auto &output = node->outputs[0U];
    // workspace作为schedule group之间的输入时需要在此处AddTensor
    // 作为schedule group之间的输出时映射为store的输出，在Store节点被AddTensor
    if (kernel.tpipe.tensors.find(output.attr.mem.tensor_id) == kernel.tpipe.tensors.cend()) {
      GELOGD("Workspace node[%s] is input in a schedule group, tensor id[%ld]", node->GetName().c_str(),
             output.attr.mem.tensor_id);
      GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(output, "workspace"), "Codegen add tensor failed");
    }
  }

  // Parse for loop
  return kernel.root_loop.ConstructFromNodes(graph.GetAllNodes(), kernel.tiler, kernel.tpipe);
}

Status Kernel::Generate(const std::string &impl_graph_name, const std::string &tiling_data, std::string &result,
                        const ascir::ImplGraph &graph) {
  stringstream ss;

  ss << this->TilingKeyFuncDeclare(impl_graph_name, tiling_data) << " {" << std::endl;

  for (auto &[id, axis] : tiler.axis_map) {
    if (IsInner(axis)) {
      continue;
    }

    if (IsOuter(axis) && !(axis.type == ascir::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1)) {
      ss << tiler.GenAxisSizeNew(axis.split_pair_other_id);
    }
    ss << tiler.GenAxisSizeNew(id);
  }

  ss << this->tiler.BlockOutterAxisDefine();
  ss << std::endl;

  std::string tmp;
  GE_CHK_STATUS_RET(this->GlobalTensorInit(tmp), "Codegen global tensor init failed");
  ss << tmp;
  ss << std::endl;
  GE_CHK_STATUS_RET(this->LocalTensorQueBufAlloc(tmp, graph), "Codegen alloc loacl tensor que buf failed");
  ss << tmp;
  GE_CHK_STATUS_RET(this->root_loop.Generate(this->tiler, this->tpipe, tmp), "Codegen root loop Generate failed");
  ss << tmp;

  ss << "}" << std::endl;

  result = ss.str();
  return ge::SUCCESS;
}

std::string Kernel::IncludeAndDefines(const std::string &kernel_task_type, bool use_list_tensor) {
  std::stringstream ss;

  ss << "#include \"kernel_operator.h\"" << std::endl;
  if (use_list_tensor) {
    ss << "#include \"kernel_operator_list_tensor_intf.h\"" << std::endl;
  }
  ss << "#include \"autofuse_tiling_data.h\"" << std::endl;
  ss << std::endl;
  ss << "using namespace AscendC;" << std::endl;
  ss << std::endl;
  ss << "KERNEL_TASK_TYPE_DEFAULT(" << kernel_task_type << ");" << std::endl;
  ss << std::endl;

  const static string kAscendcUtilsExtend = {
#include "utils_str.h"
  };

  const static string kAscendcBrcInline = {
    #include "brc_inline_api_str.h"
  };

  ss << kAscendcUtilsExtend << kAscendcBrcInline << std::endl;

  return ss.str();
}

std::string Kernel::KernelFuncDeclare(const std::string &graph_name,
                                      const ascir::FusedScheduledResult &fused_schedule_result, bool use_list_tensor,
                                      bool is_inductor) {
  const char *flags[] = {"extern \"C\"", "__global__", "__aicore__"};
  const char *return_type = "void";

  std::stringstream ss;
  for (auto flag : flags) {
    ss << flag << " ";
  }
  ss << return_type << " ";
  ss << CamelToLowerSneak(graph_name) << "(";

  if (use_list_tensor) {
    ss << GM_ADDR("inputs").AsArg() << ", ";
    ss << GM_ADDR("outputs").AsArg() << ", ";
  } else {
    for (auto &input : fused_schedule_result.input_nodes) {
      ss << GM_ADDR(GenValidName(input->GetName())).AsArg() << ", ";
    }
    for (auto &output : fused_schedule_result.output_nodes) {
      ss << GM_ADDR(GenValidName(output->GetName())).AsArg() << ", ";
    }
  }
  ss << GM_ADDR("workspace").AsArg() << ", ";
  if (is_inductor) {
    ss << "AutofuseTilingData t";
  } else {
    ss << GM_ADDR("gm_tiling_data").AsArg();
  }
  ss << ")";
  return ss.str();
}

std::string Kernel::GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data,
                                      uint32_t index, bool need_sync_all) const {
  std::stringstream ss;
  ss << (index == 0 ? "    if (" : " else if (") << CamelToLowerSneak(tiling_data)
     << ".tiling_key == " << std::to_string(index) << ") {" << std::endl;
  ss << "      " << CamelToLowerSneak(impl_graph_name) << "(";
  for (auto &input : this->inputs) {
    ss << GetInvokeArgName(input, true) << ", ";
  }
  for (auto &output : this->outputs) {
    ss << GetInvokeArgName(output, false) << ", ";
  }
  ss << this->workspace_arg.Str() << ", ";
  ss << tiling_data;
  ss << ");" << std::endl;
  if (need_sync_all) {
    ss << "      SyncAll();" << std::endl;
  }
  ss << "    }";
  return ss.str();
}

Status Kernel::GenKernelFuncByTilingKey(const ascir::FusedScheduledResult &fused_schedule_result, std::stringstream &ss,
                                        std::string &result, bool use_list_tensor, bool is_inductor) {
  std::stringstream ss1;
  std::string graph_name = GenValidName(fused_schedule_result.fused_graph_name.GetString());
  if (is_inductor) {
    ss1 << Kernel::KernelFuncDeclare(graph_name, fused_schedule_result, use_list_tensor, is_inductor) << " {"
        << std::endl;
  } else {
    ss1 << Kernel::KernelFuncDeclare(graph_name, fused_schedule_result, use_list_tensor, is_inductor) << " {"
        << std::endl;
    ss1 << "  REGISTER_TILING_DEFAULT(" << "AutofuseTilingData);" << std::endl;
    if (IsEmptyTensorSence(fused_schedule_result)) {
      ss1 << std::endl << "}" << std::endl;
      ss << ss1.str();
      result = ss.str();
      return ge::SUCCESS;
    } else {
      ss1 << "  GET_TILING_DATA(t, gm_tiling_data);" << std::endl;
    }
  }
  if (use_list_tensor) {
    ss1 << "  ListTensorDesc " << kInputTensorDescName << "((__gm__ void *)inputs);" << std::endl;
    ss1 << "  ListTensorDesc " << kOutputTensorDescName << "((__gm__ void *)outputs);" << std::endl;
  }
  std::string tiling_data_type = "AutofuseTilingData";
  std::unordered_set<const std::string *> kernel_file_ptr;
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); graph_id++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    if ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) && (scheduled_results.size() == 1) &&
        (scheduled_results[0].schedule_groups.size() == 1)) {
      auto schedule_graphs = scheduled_results[0].schedule_groups[0].impl_graphs;
      for (uint32_t i = 0; i < schedule_graphs.size(); i++) {
        ascir::ImplGraph kernel_graph(graph_name.c_str());
        kernel_graph.CopyFrom(schedule_graphs[i]);
        Kernel kernel(kernel_graph.GetName());
        kernel.SetUseListTensor(use_list_tensor);
        kernel.tiler.SetTilingCaseId(i);
        GE_CHK_STATUS_RET(Kernel::ParseGraph(kernel_graph, fused_schedule_result, kernel),
                          "Codegen parse graph failed");
        GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(ss, kernel_file_ptr));
        std::string tmp;
        GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[i].GetName(), tiling_data_type, tmp, kernel_graph),
                          "Codegen generate kernel for %s failed", schedule_graphs[i].GetName().c_str());
        ss << tmp;
        ss1 << kernel.GenTilingFuncCall(schedule_graphs[i].GetName(), "t", i);
      }
    } else {
      uint32_t function_id = kFuncIdBegin;
      for (uint32_t i = 0; i < scheduled_results.size(); i++) {
        auto schedule_groups = scheduled_results[i].schedule_groups;
        ss1 << (i == 0 ? "  if" : " else if ") << "(t." << "graph" << std::to_string(graph_id)
            << "_tiling_key == " << std::to_string(i) << ") {" << std::endl;
        std::vector<std::vector<std::string>> per_group_func_calls;
        for (uint32_t j = 0; j < schedule_groups.size(); j++) {
          std::vector<std::string> func_calls;
          auto schedule_graphs = schedule_groups[j].impl_graphs;
          for (uint32_t k = 0; k < schedule_graphs.size(); k++) {
            std::string tiling_data = "AscGraph" + std::to_string(graph_id) + "ScheduleResult" + std::to_string(i) +
                                      "G" + std::to_string(j) + "TilingData";
            ascir::ImplGraph kernel_graph(graph_name.c_str());
            kernel_graph.CopyFrom(schedule_graphs[k]);
            Kernel kernel(kernel_graph.GetName());
            kernel.SetUseListTensor(use_list_tensor);
            kernel.tiler.SetTilingCaseId(k);
            GE_CHK_STATUS_RET(Kernel::ParseGraph(kernel_graph, fused_schedule_result, kernel),
                              "Codegen parse graph failed");
            GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(ss, kernel_file_ptr));
            std::string tmp;
            GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[k].GetName(), tiling_data, tmp, kernel_graph),
                              "Codegen generate kernel for %s failed", schedule_graphs[k].GetName().c_str());
            ss << tmp;
            std::string filed_name = "t.graph" + std::to_string(graph_id) + "_result" + std::to_string(i) + "_g" +
                                     std::to_string(j) + "_tiling_data";
            bool need_sync_all = kernel.has_workspace_node && j != schedule_groups.size() - 1;
            func_calls.emplace_back(
                kernel.GenTilingFuncCall(schedule_graphs[k].GetName(), filed_name, k, need_sync_all));
          }
          per_group_func_calls.emplace_back(std::move(func_calls));
        }
        if (per_group_func_calls.size() <= kMaxGroupPerCompileUnit) {
          AppendFuncCall(ss1, per_group_func_calls.cbegin(), per_group_func_calls.cend());
        } else {
          const auto kernel_args = PackingFuncArgs(tiling_data_type, fused_schedule_result, use_list_tensor);
          const auto packing_func_names = GenPackingFunctions(ss, kernel_args, per_group_func_calls, function_id);
          GenPackingFunctionCalls(ss1, kernel_args, packing_func_names);
        }
        ss1 << "  }";
      }
      FakeTilingIds(ss, function_id);
    }
  }
  ss1 << std::endl << "}" << std::endl;
  ss << ss1.str();
  result = ss.str();
  return ge::SUCCESS;
}

void Kernel::SetUseListTensor(bool use_list_tensor) {
  use_list_tensor_ = use_list_tensor;
}

std::string Kernel::GetInvokeArgName(const GM_ADDR &gm_addr, bool input_or_output) const {
  const auto &arg_name = gm_addr.Str();
  if (!use_list_tensor_) {
    return arg_name;
  }

  std::stringstream ss;
  ss << (input_or_output ? kInputTensorDescName : kOutputTensorDescName);
  const auto &name_to_index = input_or_output ? input_name_to_index_ : output_name_to_index_;
  ss << ".GetDataPtr<__gm__ uint8_t>(" << name_to_index.at(arg_name) << ")";
  return ss.str();
}

void Kernel::AppendFuncCall(std::stringstream &ss, std::vector<std::vector<std::string>>::const_iterator begin,
                            std::vector<std::vector<std::string>>::const_iterator end) {
  for (auto it = begin; it != end; ++it) {
    for (const auto &call_statement : *it) {
      ss << call_statement;
    }
    ss << std::endl;
  }
}

std::vector<Variable> Kernel::PackingFuncArgs(const std::string &tiling_data_type,
                                              const ascir::FusedScheduledResult &fused_schedule_result,
                                              bool use_list_tensor) {
  std::vector<Variable> args;
  if (use_list_tensor) {
    args.emplace_back(Type("ListTensorDesc&"), kInputTensorDescName);
    args.emplace_back(Type("ListTensorDesc&"), kOutputTensorDescName);
  } else {
    for (auto &input : fused_schedule_result.input_nodes) {
      args.emplace_back(GM_ADDR(GenValidName(input->GetName())));
    }
    for (auto &output : fused_schedule_result.output_nodes) {
      args.emplace_back(GM_ADDR(GenValidName(output->GetName())));
    }
  }
  args.emplace_back(GM_ADDR("workspace"));
  args.emplace_back(Type(tiling_data_type + "&"), "t");
  return args;
}

std::vector<std::string> Kernel::GenPackingFunctions(std::stringstream &ss_define,
                                                     const std::vector<Variable> &kernel_args,
                                                     const std::vector<std::vector<std::string>> &per_group_func_calls,
                                                     uint32_t &function_id) {
  std::vector<std::string> func_names;
  auto remaining_groups = static_cast<int64_t>(per_group_func_calls.size());
  auto begin = per_group_func_calls.cbegin();
  while (remaining_groups > 0) {
    const auto num = std::min(remaining_groups, kMaxGroupPerCompileUnit);
    const auto end = begin + num;
    const auto &func_name = "packed_functions_" + std::to_string(function_id);
    // codegen packing func definition
    ss_define << PackingFuncDeclare(func_name, kernel_args) << ";" << std::endl;
    ss_define << "#if TILING_KEY_VAR == " << function_id << std::endl;
    ss_define << PackingFuncDeclare(func_name, kernel_args) << "{" << std::endl;
    AppendFuncCall(ss_define, begin, end);
    ss_define << "}" << std::endl;
    ss_define << "#endif" << std::endl;
    remaining_groups -= num;
    begin += num;
    function_id += 1;
    func_names.emplace_back(func_name);
  }
  return func_names;
}

std::string Kernel::PackingFuncDeclare(const std::string &func_name, const std::vector<Variable> &kernel_args) {
  std::stringstream ss;
  ss << "extern \"C\" __aicore__ void ";
  ss << func_name << "(";
  std::vector<std::string> args;
  args.reserve(kernel_args.size());
  for (const auto &arg : kernel_args) {
    args.emplace_back(arg.AsArg());
  }
  ss << ge::StringUtils::Join(args.cbegin(), args.cend(), ", ");
  ss << ")";
  return ss.str();
}

void Kernel::GenPackingFunctionCalls(stringstream &ss, const vector<Variable> &kernel_args,
                                     const vector<std::string> &func_names) {
  std::vector<std::string> args;
  args.reserve(kernel_args.size());
  for (const auto &arg : kernel_args) {
    args.emplace_back(arg.Str());
  }
  const auto &func_args = ge::StringUtils::Join(args.cbegin(), args.cend(), ", ");
  for (const auto &func_name : func_names) {
    std::string function_id = func_name.substr(func_name.rfind("_") + 1);
    ss << "    " << func_name << "(" << func_args << ");" << std::endl;
  }
}

void Kernel::FakeTilingIds(stringstream &ss, uint32_t function_id_end) {
  if (function_id_end != kFuncIdBegin) {
    ss << "inline void fake_tiling_ids() {" << std::endl;
    ss << "  int32_t g_tilingKey = -1;" << std::endl;
    ss << "  if (TILING_KEY_IS(0)) {}" << std::endl;
    for (uint32_t function_id = kFuncIdBegin; function_id < function_id_end; ++function_id) {
      ss << "  if (TILING_KEY_IS(" << function_id << ")) {}" << std::endl;
    }
    ss << "}" << std::endl;
  }
}

Status Kernel::GenerateKernelByNode(stringstream &ss, std::unordered_set<const std::string *> &kernel_file_ptr) {
  const string kAscendcBitwise_andStr = {
    #include "bitwise_and_str.h"
  };
  const string kAscendcDuplicateStr = {
    #include "duplicate_str.h"
  };
  const string kAscendcBroadcastStr = {
    #include "broadcast_str.h"
  };
  const string kAscendcCastStr = {
    #include "cast_str.h"
  };
  const string kAscendcClipbyvalueStr = {
    #include "clipbyvalue_str.h"
  };
  const string kAscendcCompareStr = {
    #include "compare_str.h"
  };
  const string kAscendcCompareV2Str = {
    #include "compare_v2_str.h"
  };
  string kAscendcConcatStr = {
    #include "concat_str.h"
  };
  const string kAscendcDatacopyStr = {
    #include "datacopy_str.h"
  };
  const string kAscendcIsfiniteStr = {
    #include "isfinite_str.h"
  };
  const string kAscendcIsnanStr = {
    #include "isnan_str.h"
  };
  const string kAscendcLogical_notStr = {
    #include "logical_not_str.h"
  };
  const string kAscendcLogicalStr = {
    #include "logical_str.h"
  };
  const string kAscendcPowStr = {
    #include "pow_str.h"
  };
  const string kAscendcReciprocalStr = {
    #include "reciprocal_str.h"
  };
  const string kAscendcReduce_initStr = {
    #include "reduce_init_str.h"
  };
  const string kAscendcRemovePadStr = {
    #include "removepad_str.h"
  };
  const string kAscendcReduce_prodStr = {
    #include "reduce_prod_str.h"
  };
  const string kAscendcReduceStr = {
    #include "reduce_str.h"
  };
  const string kAscendcRsqrtStr = {
    #include "rsqrt_str.h"
  };
  const string kAscendcScalar_divStr = {
    #include "scalar_div_str.h"
  };
  const string kAscendcFloorDivStr = {
    #include "floor_div_str.h"
  };
  const string kAscendcSigmoidStr = {
    #include "sigmoid_str.h"
  };
  const string kAscendcSignStr = {
    #include "sign_str.h"
  };
  const string kAscendcWhereStr = {
    #include "where_str.h"
  };
  const string kAscendcGatherStr = {
    #include "gather_str.h"
  };

  const string kAscendcSubsStr = {
    #include "subs_str.h"
  };

  const string kAscendcTranposeBaseTypeStr = {
    #include "transpose_base_type_str.h"
  };

  const string kAscendcTranposeStr = {
    #include "transpose_str.h"
  };

  std::unordered_map<std::string, std::vector<std::reference_wrapper<const std::string>>> call2file{
      {BitwiseAnd::Type, {kAscendcBitwise_andStr}},
      {Broadcast::Type, {kAscendcDuplicateStr, kAscendcBroadcastStr}},
      {Cast::Type, {kAscendcCastStr}},
      {ClipByValue::Type, {kAscendcClipbyvalueStr}},
      {Ge::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {Eq::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {Ne::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {Gt::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {Le::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {Lt::Type, {kAscendcCompareStr, kAscendcCompareV2Str}},
      {RemovePad::Type, {kAscendcRemovePadStr}},
      {Concat::Type, {kAscendcConcatStr}},
      {Load::Type, {kAscendcDatacopyStr}},
      {Store::Type, {kAscendcDatacopyStr}},
      {IsFinite::Type, {kAscendcIsfiniteStr}},
      {Isnan::Type, {kAscendcIsnanStr}},
      {LogicalNot::Type, {kAscendcLogical_notStr}},
      {LogicalOr::Type, {kAscendcLogicalStr}},
      {LogicalAnd::Type, {kAscendcLogicalStr}},
      {Pow::Type, {kAscendcPowStr}},
      {Reciprocal::Type, {kAscendcReciprocalStr}},
      {Max::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Sum::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Min::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Mean::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Prod::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Any::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {All::Type, {kAscendcReduce_initStr, kAscendcReduceStr}},
      {Rsqrt::Type, {kAscendcRsqrtStr}},
      {Div::Type, {kAscendcScalar_divStr}},
      {TrueDiv::Type, {kAscendcScalar_divStr}},
      {Sub::Type, {kAscendcSubsStr}},
      {Sigmoid::Type, {kAscendcSigmoidStr}},
      {Sign::Type, {kAscendcCastStr, kAscendcSignStr}},
      {Gather::Type, {kAscendcGatherStr}},
      {Transpose::Type, {kAscendcTranposeBaseTypeStr, kAscendcTranposeStr}},
      {Where::Type, {kAscendcDuplicateStr, kAscendcWhereStr}},
      {Select::Type, {kAscendcDuplicateStr, kAscendcWhereStr}},
      {FloorDiv::Type, {kAscendcFloorDivStr}}};
  if (this->root_loop.bodys.size() == 0) {
    GELOGE(ge::FAILED, "loop ptr is null, Kernel Generate need after parse graph");
    return ge::FAILED;
  }
  Loop *root_ptr = &(this->root_loop);
  while (root_ptr) {
    Loop *ptr = nullptr;
    for (const auto &loop : root_ptr->bodys) {
      if (loop.type == LoopType::CALL && call2file.find(loop.call->type) != call2file.end()) {
        for (const auto &file : call2file.at(loop.call->type)) {
          if (kernel_file_ptr.find(&(file.get())) == kernel_file_ptr.end()) {
            kernel_file_ptr.insert(&(file.get()));
            ss << file.get();
          }
        }
      } else if (loop.type == LoopType::LOOP) {
        ptr = loop.loop;
      }
    }
    root_ptr = ptr;
  }
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(Data, ApiCall, Data);
REGISTER_API_CALL_INFO(Scalar, ApiCall, Scalar);
REGISTER_API_CALL_INFO(IndexExpr, ApiCall, IndexExpr);
REGISTER_API_CALL_INFO(Output, ApiCall, Output);
REGISTER_API_CALL_INFO(Workspace, ApiCall, Workspace);
REGISTER_API_CALL_INFO(Load, ApiCall, Load);
REGISTER_API_CALL_INFO(Broadcast, ApiCall, Broadcast);
REGISTER_API_CALL_INFO(Nop, ApiCall, Nop);
REGISTER_API_CALL_INFO(Cast, ApiCall, Cast);
REGISTER_API_CALL_INFO(Abs, ApiCall, Abs);
REGISTER_API_CALL_INFO(Exp, ApiCall, Exp);
REGISTER_API_CALL_INFO(RemovePad, ApiCall, RemovePad);
REGISTER_API_CALL_INFO(Ln, ApiCall, Ln);
REGISTER_API_CALL_INFO(Sqrt, ApiCall, Sqrt);
REGISTER_API_CALL_INFO(Rsqrt, ApiCall, RsqrtExtend);
REGISTER_API_CALL_INFO(Neg, ApiCall, Neg);
REGISTER_API_CALL_INFO(Relu, ApiCall, Relu);
REGISTER_API_CALL_INFO(Reciprocal, ApiCall, ReciprocalExtend);
REGISTER_API_CALL_INFO(Sign, ApiCall, SignExtend);
REGISTER_API_CALL_INFO(Isnan, ApiCall, IsnanExtend);
REGISTER_API_CALL_INFO(IsFinite, ApiCall, IsFiniteExtend);
REGISTER_API_CALL_INFO(LogicalNot, ApiCall, LogicalNot);
REGISTER_API_CALL_INFO(Max, ApiCall, Max);
REGISTER_API_CALL_INFO(Sum, ApiCall, Sum);
REGISTER_API_CALL_INFO(Min, ApiCall, Min);
REGISTER_API_CALL_INFO(Mean, ApiCall, Mean);
REGISTER_API_CALL_INFO(Prod, ApiCall, Prod);
REGISTER_API_CALL_INFO(Any, ApiCall, Any);
REGISTER_API_CALL_INFO(All, ApiCall, All);
REGISTER_API_CALL_INFO(Where, ApiCall, Where);
REGISTER_API_CALL_INFO(Select, ApiCall, Where);
REGISTER_API_CALL_INFO(Ge, ApiCall, GE);
REGISTER_API_CALL_INFO(Eq, ApiCall, EQ);
REGISTER_API_CALL_INFO(Ne, ApiCall, NE);
REGISTER_API_CALL_INFO(Gt, ApiCall, GT);
REGISTER_API_CALL_INFO(Le, ApiCall, LE);
REGISTER_API_CALL_INFO(Lt, ApiCall, LT);
REGISTER_API_CALL_INFO(Sigmoid, ApiCall, SigmoidExtend);
REGISTER_API_CALL_INFO(Ub2ub, ApiCall, DataCopy);