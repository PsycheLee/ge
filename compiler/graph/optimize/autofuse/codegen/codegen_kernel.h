#ifndef __CODEGEN_KERNEL_H__
#define __CODEGEN_KERNEL_H__

#include "ascir.h"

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
  static const std::string& DtypeName(ge::DataType dtype);
  static const Type GlobalTensorTypes(ge::DataType dtype);
  static const Type LocalTensorTypes(ge::DataType dtype);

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

  explicit Tensor(const ascir::TensorAttr& tensor, const std::string& name = "");
  explicit Tensor(const ascir::TensorAttr& tensor, const ascir::SizeExpr& value, const std::string& name = "");
  explicit Tensor(const ascir::TensorAttr& tensor, const float value, const std::string& name = "");

  // For GlobalTensor
  std::string SetGlobalBuffer(GM_ADDR global, const std::string& offset="") const;

  inline ascir::SizeExpr GetTensorSize() const {
    ascir::SizeExpr size = ge::Symbol(1);
    for (size_t i = 0; i < axis_size.size(); i++) {
      size = ge::sym::Mul(size, axis_size[i]);
    }
    return size;
  }
};

std::string PositionValue(ascir::Position position);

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

  TQue(ascir::QueId id, ascir::Position position);
  std::string AllocBuf(const bool with_define=true) const;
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

  TBuf(ascir::BufId id, const ascir::Position position);
  std::string AllocBuf() const;
};

class Tiler : public Code {
 public:
  Variable tiling_data;

  Int block_dim;
  std::map<ascir::AxisId, codegen::Axis> axis;
  std::vector<std::pair<ge::Expression, ge::Expression>> sizes;
  mutable std::vector<std::pair<ge::Expression, ge::Expression>> actual_sizes;

  explicit Tiler(const std::string &tiling_data_type = "TilingData", const std::string &tiling_data_name = "t");

  // parse
  void AddSizeVar(ascir::SizeVar size);
  void AddAxis(const ascir::Axis &axis);
  const bool IsFrom(ascir::AxisId src, ascir::AxisId dst) const;

  // generate
  std::string Str() const override;
  std::string Size(const ascir::SizeExpr& size, bool using_int_tiling_data=false) const;
  std::string ActualSize(const ascir::SizeExpr& size, bool using_int_tiling_data=false) const;
  std::string Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                     const std::vector<ascir::SizeExpr> &strides) const;
  std::string BlkNum(ge::DataType dtype, const ascir::SizeExpr& size) const;
  std::string BlkNumDiff(ge::DataType dtype, const ascir::SizeExpr& size_a, const ascir::SizeExpr& size_b) const;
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

  std::string LoopSizeCal() const;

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

  TPipe(const std::string &name, const Tiler &tiler);
  Tensor& AddTensor(const Tensor &tensor);
  Tensor& AddTensor(const ascir::TensorAttr &tensor, const std::string& name = "");
  Tensor& AddTensor(const ascir::TensorAttr &tensor, const float const_value, const std::string& name = "");
  Tensor& AddTensor(const ascir::TensorAttr &tensor, const ascir::SizeExpr& const_value, const std::string& name = "");

  const TQue &GetQue(const ascir::QueId id) const;
  const TBuf &GetBuf(const ascir::BufId id) const;
  const Tensor &GetTensor(const ascir::TensorId id) const;

  std::string InitTQueBuffers(const TQue &que) const;
  std::string InitTBufBuffer(const TBuf &buf) const;

  std::string TensorAlloc(const Tensor& tensor) const;
  std::string TensorSizeCalc() const;
  std::string TensorActualSizeCalc(const ascir::TensorId id) const;
  std::string MergeScopeSizeCalc() const;
  std::string LocalTBufAlloc() const;
  std::string TmpBufAlloc() const;
  std::string LocalTQueAlloc() const;
  std::string LocalTensorQueBufAlloc() const;
  std::string SyncMte3ToMte2(const Tensor in_tensor) const;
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

struct ApiCall {
  ascir::ComputeUnit unit;
  std::string type;
  std::vector<const ApiTensor*> inputs;
  std::vector<ApiTensor> outputs;

  explicit ApiCall(const ascir::NodeView &node);
  virtual std::string Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis) const;

  void WaitInputs(const TPipe& tpipe, std::stringstream& ss) const;
  void AllocOutputs(const TPipe& tpipe, std::stringstream& ss) const;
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
  void ConstructFromNodes(ascir::NodeViewVisitorConst nodes);
  void Destruct();

  std::string Generate(const Tiler& tiler, const TPipe& tpipe) const;

 private:
  void GenerateLoop(const Tiler& tiler, const TPipe& tpipe, std::vector<ascir::AxisId>& current_axis, std::stringstream& ss) const;
  void GenerateBody(const Tiler& tiler, const TPipe& tpipe, std::vector<ascir::AxisId>& current_axis, std::stringstream& ss) const;
};

class KernelUtils {
 public:
  static std::string Max();
  static std::string Sum();
  static std::string BlkNum(ge::DataType dtype);
  static std::string BlkAlign(ge::DataType dtype = ge::DT_UINT8);
  static std::string SizeAlign();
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

  static Kernel ParseGraph(const ascir::ImplGraph &graph);
  std::string Generate(const std::string &impl_graph_name);

  static std::string IncludeAndDefines(const std::string &graph_name);
  std::string TilingKeyFuncDeclare(const std::string &impl_graph_name) const;
  std::string GenKernelFuncByTilingKey(const std::vector<ascir::ImplGraph>& impl_graphs) const;
  std::string KernelFunctionDeclare() const;
  std::string GlobalTensorInit() const;
  std::string LocalTensorQueBufAlloc() const;
  std::string TmpBufAlloc() const;
};
}

std::ostream &operator<<(std::ostream &os, const codegen::Code &obj);

#endif
