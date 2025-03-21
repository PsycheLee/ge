/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __CODEGEN_KERNEL_H__
#define __CODEGEN_KERNEL_H__

#include <set>
#include "ascir.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "schedule_result.h"

namespace codegen {
class Code {
 public:
  virtual std::string Str() const = 0;
};

class Type : public Code {
 public:
  const std::string name;

  explicit Type(const std::string& name);
  std::string Str() const override;
};

const Type Void_t{"void"};
const Type Int_t{"int"};
const Type Int32_t{"int32_t"};
const Type Int64_t{"int64_t"};
const Type Uint32_t{"uint32_t"};
const Type Half_t{"half"};
const Type GM_ADDR_t{"GM_ADDR"};

class Variable : public Code {
public:
  const Type type;
  const std::string name;

  Variable(const Type &type, const std::string &name);
  std::string Str() const override;
  std::string AsArg() const;
  std::string Define(std::string &&init = "", bool define_const = false) const;
  inline std::string DefineConst(std::string &&init = "") const {
    return Define(std::move(init), true);
  }
  std::string DefineConstReciprocal() const;
};

struct Int : public Variable {
  explicit inline Int(const std::string &name) : Variable(Int_t, name) {}
};

struct GM_ADDR : public Variable {
  explicit inline GM_ADDR(std::string name) : Variable{GM_ADDR_t, name} {};
};

struct Uint32 : public Variable {
  explicit inline Uint32(const std::string &name) : Variable(Uint32_t, name) {}
};

class Axis : public ascir::Axis, public Variable {
 public:
  using ascir::Axis::type;
  explicit Axis(const ascir::Axis &axis);

  Variable loop_size;
  Int axis_size;
  Int tail_size;

  ascir::SizeExpr elem_size_expr;
  ascir::SizeExpr actual_size_expr;
  ge::Expression size_expr;

  Int elem_size;
  Int actual_size;
};

class Tensor : public Variable {
 public:
  static Status DtypeName(ge::DataType dtype, std::string &dtype_name);
  static const Type GlobalTensorTypes(std::string &dtype_name);
  static const Type LocalTensorTypes(std::string &dtype_name);

  ascir::TensorId id;
  ge::DataType dtype;
  ge::AllocType alloc_type;
  ascir::Position position;

  vector<ascir::AxisId> axis;
  vector<ascir::SizeExpr> axis_size;
  vector<ascir::SizeExpr> axis_strides;
  vector<uint32_t> vectorized_axis_pos;
  vector<ascir::AxisId> vectorized_axis;
  vector<ascir::SizeExpr> vectorized_strides;

  ascir::QueId que_id;
  ascir::BufId buf_id;

  Uint32 size; /** Que/Buf size in element number */
  Uint32 actual_size;
  Uint32 que_depth;
  Uint32 que_buf_num;

  float const_value; /** Constant node value */
  ascir::SizeExpr const_value_expr; /** Constant node value */
  uint32_t que_depth_value;
  uint32_t que_buf_num_value;

  ascir::MergeScopeId merge_scope;
  bool is_constant{false};
  bool has_block_merged{false};

  explicit Tensor(const ascir::TensorAttr& tensor, std::string &dtype_name, const std::string& name = "");
  explicit Tensor(const ascir::TensorAttr& tensor, std::string &dtype_name, const ascir::SizeExpr& value, const std::string& name = "");
  explicit Tensor(const ascir::TensorAttr& tensor, std::string &dtype_name, const float value, const std::string& name = "");

  // For GlobalTensor
  Status SetGlobalBuffer(GM_ADDR global, const std::string& offset, std::string &result) const;

  inline ascir::SizeExpr GetTensorSize() const {
    ascir::SizeExpr size = ge::Symbol(1);
    for (size_t i = 0; i < axis_size.size(); i++) {
      size = ge::sym::Mul(size, axis_size[i]);
    }
    return size;
  }
  Status Init() {
    for (auto vec_axis : this->vectorized_axis) {
      auto pos = std::find(this->axis.begin(), this->axis.end(), vec_axis);
      if (pos == this->axis.end()) {
        GELOGE(ge::FAILED, "Codegen vectorized axis[%ld] not found", vec_axis);
        return ge::FAILED;
      }
  
      this->vectorized_axis_pos.push_back(pos - this->axis.begin());
    }
    return ge::SUCCESS;
  }
};

Status PositionValue(ascir::Position position, std::string &result);

class MergeScope {
 public:
  ascir::MergeScopeId id;
  ascir::Position position;
  std::vector<ascir::TensorId> tensors;

  Uint32 size;
  Uint32 depth;
  Uint32 buf_num;

  MergeScope(ascir::MergeScopeId id, ascir::Position position);
};

class TQue : public Variable {
 public:
  ascir::QueId id;
  ascir::Position position;
  std::set<ascir::MergeScopeId> merge_scopes;
  std::set<ascir::TensorId> not_merge_tensors;

  Uint32 size;
  Uint32 depth;
  Uint32 buf_num;

  Variable buf;

  TQue(ascir::QueId id, ascir::Position position, std::string &position_name);
  TQue(ascir::QueId id,
       ascir::Position src_position,
       const std::string &src_position_name,
       const std::string &dst_position_name);
  std::string AllocBuf(const bool with_define = true) const;
  std::string EnqueBuf() const;
  std::string DequeBuf(const bool is_unit_first) const;
  std::string FreeBuf() const;
};

class TBuf : public Variable {
 public:
  ascir::BufId id;
  ascir::Position position;
  std::set<ascir::MergeScopeId> merge_scopes;
  std::set<ascir::TensorId> not_merge_tensors;

  Uint32 size;

  Variable buf;

  TBuf(ascir::BufId id, const ascir::Position position, std::string &position_name);
  std::string AllocBuf() const;
};

class Tiler : public Code {
 public:
  Variable tiling_data;
  Variable gm_tiling;

  Int block_dim;
  std::map<ascir::AxisId, codegen::Axis> axis;
  std::vector<std::pair<ge::Expression, ge::Expression>> sizes;
  mutable std::vector<std::pair<ge::Expression, ge::Expression>> actual_sizes;
  mutable std::map<ascir::Axis::Type, std::vector<ascir::AxisId>> merged_axis_ids;
  mutable std::set<ascir::AxisId> candidate_axis;

  explicit Tiler(const std::string &tiling_data_type = "TilingData", const std::string &tiling_data_name = "t");

  // parse
  void AddSizeVar(ascir::SizeVar size);
  Status AddAxis(const ascir::Axis &axis);
  void GetOriginalMergedAxis(const ascir::Axis &current_axis, std::vector<ascir::AxisId> &results);
  void AddMergedOriginAxis();
  void CollectCandidateAxis(const ascir::Axis &current_axis);
  const bool IsFrom(ascir::AxisId src, ascir::AxisId dst) const;

  // generate
  std::string Str() const override;
  std::string Size(const ascir::SizeExpr& size, bool using_int_tiling_data=false) const;
  std::string ActualSize(const ascir::SizeExpr& size, bool using_int_tiling_data=false) const;
  std::string Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                     const std::vector<ascir::SizeExpr> &strides) const;
  Status BlkNum(ge::DataType dtype, const ascir::SizeExpr& size, std::string &result) const;
  Status BlkNumDiff(ge::DataType dtype, const ascir::SizeExpr& size_a, const ascir::SizeExpr& size_b, std::string &result) const;
  std::string TensorVectorizedOffset(const std::vector<ascir::AxisId> &current_axis, const Tensor &tensor) const;
  std::string TensorVectorizedSize(const Tensor &tensor) const;
  std::string TensorActualSize(const Tensor &tensor) const;
  const Axis& GetAxis(const ascir::AxisId id) const;
  std::string AxisSize(const ascir::AxisId id) const;
  std::string AxisSize(const Axis& axis) const;
  std::string AxisName(const ascir::AxisId axis_id) const;

  /** 根据tiling参数GM地址获取tiling_data */
  std::string TilingDataDefine(GM_ADDR tiling_data_arg) const;

  /**
   * 定义Block外轴，并用blockidx初始化。
   */
  std::string BlockOutterAxisDefine();

  Status LoopSizeCal(std::string &result) const;

  /* 尾块生成处理 */
  std::string GenAxisSizeNew(const ascir::AxisId id) const;
  std::string GenInnerLoopSizeAndActualSize(const ascir::AxisId id) const;
  std::string CalcFromAxis(const ascir::AxisId id) const;

  private:
  Axis& _GetAxis(const ascir::AxisId id);
};

class TPipe : public Variable {
 public:
  const Tiler& tiler;
  Variable tmp_buf;
  map<ascir::TensorId, Tensor> tensors;
  map<ascir::MergeScopeId, MergeScope> merge_scopes;
  map<ascir::QueId, TQue> ques;
  map<ascir::BufId, TBuf> bufs;
  bool has_block_merged{false};
  std::set<ascir::QueId> load_store_qids;

  TPipe(const std::string &name, const Tiler &tiler);
  Status AddTensor(const Tensor &tensor);
  Status AddTensor(const ascir::TensorAttr &tensor_attr, const std::string& name = "");
  Status AddTensor(const ascir::TensorAttr &tensor_attr, const float const_value, const std::string& name = "");
  Status AddTensor(const ascir::TensorAttr &tensor_attr, const ascir::SizeExpr& const_value, const std::string& name = "");

  const TQue &GetQue(const ascir::QueId id) const;
  const TBuf &GetBuf(const ascir::BufId id) const;
  const Tensor &GetTensor(const ascir::TensorId id) const;

  Status InitTQueBuffers(const TQue &que, std::string &result) const;
  Status InitTBufBuffer(const TBuf &buf, std::string &result) const;

  Status TensorAlloc(const Tensor& tensor, std::string &result) const;
  std::string TensorSizeCalc() const;
  std::string TensorActualSizeCalc(const ascir::TensorId id) const;
  Status MergeScopeSizeCalc(std::string &result) const;
  Status LocalTBufAlloc(std::string &result) const;
  std::string TmpBufAlloc() const;
  Status LocalTQueAlloc(std::string &result) const;
  Status LocalTensorQueBufAlloc(std::string &result) const;
  std::string SyncMte3ToMte2(const Tensor in_tensor) const;
  void CheckNonContinousMerge(const ascir::TensorId tensor_id);
};

struct ApiCall;
struct Loop;

struct LoopBody {
  enum { CALL, LOOP } type;
  union {
    ApiCall *call;
    Loop *loop;
  };
};

struct ApiTensor {
  ascir::TensorId id;
  struct ApiTensor* reuse_from;
  struct ApiTensor* reuse_next;
  const ApiCall* write;
  std::vector<const ApiCall*> reads;

  ApiTensor();
};

struct ApiAttr {
  ge::Expression offset;
};

struct ApiCall {
  ascir::ComputeUnit unit;
  std::string type;
  std::vector<const ApiTensor*> inputs;
  std::vector<ApiTensor> outputs;
  ApiAttr api_attr;

  explicit ApiCall(const ascir::NodeView &node);
  virtual Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, std::string &result) const;

  void WaitInputs(const TPipe& tpipe, std::stringstream& ss) const;
  Status AllocOutputs(const TPipe& tpipe, std::stringstream& ss) const;
  void SyncOutputs(const TPipe& tpipe, std::stringstream& ss) const;
  void FreeInputs(const TPipe& tpipe, std::stringstream& ss) const;
  void FreeUnusedOutputs(const TPipe &tpipe, std::stringstream &ss) const;
};

struct Loop {
  ascir::AxisId axis;
  struct Loop* parent;
  std::vector<LoopBody> body;

  explicit Loop(const ascir::AxisId axis);

  void AddLoop(Loop *loop);
  void AddCall(ApiCall *call);

  /* 将会通过new 申请内存，需要通过Destruct释放 */
  Status ConstructFromNodes(ascir::NodeViewVisitorConst nodes);
  void Destruct();

  std::string Generate(const Tiler& tiler, const TPipe& tpipe) const;

 private:
  void GenerateLoop(const Tiler& tiler, const TPipe& tpipe, std::vector<ascir::AxisId>& current_axis, std::stringstream& ss) const;
  Status GenerateBody(const Tiler& tiler, const TPipe& tpipe, std::vector<ascir::AxisId>& current_axis, std::stringstream& ss) const;
  void GenerateBlockGetAxesIndices(const Tiler &tiler, const TPipe &tpipe, const Axis &axis,
                                   std::stringstream &ss) const;
  void GenerateBlockUpdateAxesIndices(const Tiler &tiler, const TPipe &tpipe, const Axis &axis,
                                      std::stringstream &ss) const;
};

struct DataCopyParams {
  std::vector<ascir::SizeExpr> outer_repeats;
  std::vector<ascir::SizeExpr> gm_strides;
  std::vector<ascir::SizeExpr> ub_strides;
  ascir::SizeExpr block_count = ge::ops::One;
  ascir::SizeExpr block_len = ge::ops::One;
  ascir::SizeExpr src_stride = ge::ops::Zero;
  ascir::SizeExpr dst_stride = ge::ops::Zero;
};

struct AxisInfo {
  ascir::SizeExpr prev_repeat = ge::ops::One;
  ascir::SizeExpr prev_axis_stride = ge::ops::One;
  ascir::SizeExpr prev_vectorized_axis_stride = ge::ops::One;
};

struct MergeInfo {
  std::vector<ascir::SizeExpr> merge_repeats;
  std::vector<ascir::SizeExpr> merge_gm_strides;
  std::vector<ascir::SizeExpr> merge_ub_strides;
};

class KernelUtils {
 public:
  static std::string Max();
  static std::string Sum();
  static Status BlkNum(ge::DataType dtype, std::string &result);
  static Status BlkAlign(ge::DataType dtype, std::string &result);
  static std::string SizeAlign();
  static std::string GetAxesIndices();
  static std::string UpdateAxesIndices();
  static std::string GetGmOffset();
};

class Kernel {
 public:
  GM_ADDR workspace_arg;
  std::vector<GM_ADDR> inputs;
  std::vector<ascir::TensorId> input_tensors;
  std::vector<GM_ADDR> outputs;
  std::vector<ascir::TensorId> output_tensors;
  std::vector<ascir::TensorId> constant_tensors;
  std::vector<GM_ADDR> workspaces;
  std::vector<ascir::TensorId> workspace_tensors;

  std::string name;

  Tiler tiler;
  TPipe tpipe;
  Loop root_loop;

  Kernel(const std::string& name);
  ~Kernel();

  static Status ParseGraph(const ascir::ImplGraph &graph, const ascir::ScheduleResult &schedule_result, Kernel &kernel);
  Status Generate(const std::string &impl_graph_name, const std::string &tiling_data, std::string &result);

  static std::string IncludeAndDefines(const std::string &graph_name);
  std::string TilingKeyFuncDeclare(const std::string &impl_graph_name, const std::string &tiling_data) const;
  std::string GenTilingFuncCall(const std::string& impl_graph_name, const std::string& tiling_data_name,
                                uint32_t index) const;
  static std::string KernelFuncDeclare(const std::string& graph_name, const ascir::ScheduleResult& schedule_result);
  Status GlobalTensorInit(std::string &result) const;
  Status LocalTensorQueBufAlloc(std::string &result) const;
  static Status GenKernelFuncByTilingKey(const ascir::HintGraph& graph,
                                              const std::vector<ascir::ScheduleResult>& schedule_results,
                                              std::stringstream& ss, std::string &result);
};
}

std::ostream &operator<<(std::ostream &os, const codegen::Code &obj);

#endif
