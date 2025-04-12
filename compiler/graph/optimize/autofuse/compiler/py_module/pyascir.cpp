#include "pyascir.h"

#include <Python.h>
#include <structmember.h>
#include <google/protobuf/text_format.h>
#include "proto/ge_ir.pb.h"

#include "graph/operator.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "graph/detail/model_serialize_imp.h"

#include "ascend_ir.h"
#include "ascend_ir_def.h"
#include "ascend_reg_ops.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "graph/symbolic.h"
#include "graph/def_types.h"
#include "graph_utils_ex.h"
#include "pyascir_common_utils.h"
#include "pyascir_types.h"
#include "ascgen_log.h"
namespace {
inline constexpr char index_attr[] = "index";
inline constexpr char value_attr[] = "value";
inline constexpr char expr_attr[] = "expr";
inline constexpr char offset_attr[] = "offset";
struct DTypeEntry {
  const char *py_name{nullptr};
  int64_t dtype_value{-1};
};
static const DTypeEntry dtype_entries[] = {
    {"float32", ge::DT_FLOAT},
    {"float16", ge::DT_FLOAT16},
    {"int8", ge::DT_INT8},
    {"int32", ge::DT_INT32},
    {"uint8", ge::DT_UINT8},
    {"int16", ge::DT_INT16},
    {"uint16", ge::DT_UINT16},
    {"uint32", ge::DT_UINT32},
    {"int64", ge::DT_INT64},
    {"uint64", ge::DT_UINT64},
    {"double", ge::DT_DOUBLE},
    {"bool", ge::DT_BOOL},
    {"string", ge::DT_STRING},
    {"dual_sub_int8", ge::DT_DUAL_SUB_INT8},
    {"dual_sub_uint8", ge::DT_DUAL_SUB_UINT8},
    {"complex64", ge::DT_COMPLEX64},
    {"complex128", ge::DT_COMPLEX128},
    {"qint8", ge::DT_QINT8},
    {"qint16", ge::DT_QINT16},
    {"qint32", ge::DT_QINT32},
    {"quint8", ge::DT_QUINT8},
    {"quint16", ge::DT_QUINT16},
    {"resource", ge::DT_RESOURCE},
    {"string_ref", ge::DT_STRING_REF},
    {"dual", ge::DT_DUAL},
    {"variant", ge::DT_VARIANT},
    {"bf16", ge::DT_BF16},
    {"undefined", ge::DT_UNDEFINED},
    {"int4", ge::DT_INT4},
    {"uint1", ge::DT_UINT1},
    {"int2", ge::DT_INT2},
    {"uint2", ge::DT_UINT2},
    {"complex32", ge::DT_COMPLEX32},
    {"hifloat8", ge::DT_HIFLOAT8},
    {"float8_e5m2", ge::DT_FLOAT8_E5M2},
    {"float8_e4m3fn", ge::DT_FLOAT8_E4M3FN},
    {"float8_e8m0", ge::DT_FLOAT8_E8M0},
    {"float6_e3m2", ge::DT_FLOAT6_E3M2},
    {"float6_e2m3", ge::DT_FLOAT6_E2M3},
    {"float4_e2m1", ge::DT_FLOAT4_E2M1},
    {"float4_e1m2", ge::DT_FLOAT4_E1M2},
};
}
/** OpsOperatorAttr include sched api */
namespace pyascir {
class ApiInfo {
 public:
  struct Object {
    PyObject_HEAD ge::ApiInfo *api_info;
  };
  static PyTypeObject type;
  static PyGetSetDef GetSetters[];
  static void Dealloc(PyObject *self);
  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr);
  static PyObject *get(PyObject *self, void *closure);
  static int set(PyObject *self, PyObject *value, void *closure);
};

void ApiInfo::Dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}

int ApiInfo::set(PyObject *self, PyObject *value, void *closure) {
  const char *val = PyUnicode_AsUTF8(value);
  static const map<string, ge::ComputeType> name_to_type = {
      {"load", ge::ComputeType::kComputeLoad},
      {"store", ge::ComputeType::kComputeStore},         {"elemwise", ge::ComputeType::kComputeElewise},
      {"broadcast", ge::ComputeType::kComputeBroadcast}, {"reduce", ge::ComputeType::kComputeReduce},
      {"transpose", ge::ComputeType::kComputeTranspose},  {"concat", ge::ComputeType::kComputeConcat},
  };

  auto type_iter = name_to_type.find(string(val));
  if (type_iter == name_to_type.end()) {
    PyErr_SetString(PyExc_ValueError, "unknown compute type");
    return -1;
  }

  auto hint_type = (ApiInfo::Object *)self;
  hint_type->api_info->compute_type = type_iter->second;
  return 0;
}

PyObject *ApiInfo::get(PyObject *self, void *closure) {
  auto hint_type = (ApiInfo::Object *)self;
  if (hint_type->api_info == nullptr) {
    return PyUnicode_FromString("unknown");
  }
  static const map<ge::ComputeType, string> type_to_name = {
      {ge::ComputeType::kComputeLoad, "load"},
      {ge::ComputeType::kComputeStore, "store"},         {ge::ComputeType::kComputeReduceStore, "reduce_store"},
      {ge::ComputeType::kComputeElewise, "elewise"},     {ge::ComputeType::kComputeBroadcast, "broadcast"},
      {ge::ComputeType::kComputeReduce, "reduce"},       {ge::ComputeType::kComputeTranspose, "transpose"},
      {ge::ComputeType::kComputeConcat, "concat"},
  };

  auto type_iter = type_to_name.find(hint_type->api_info->compute_type);
  if (type_iter == type_to_name.end()) {
    return PyUnicode_FromString("unknown");
  }
  return PyUnicode_FromString(type_iter->second.c_str());
}

PyObject *ApiInfo::FromAscNode(ge::AscNodeAttr &node_attr) {
  auto hint_type = (ApiInfo::Object *)ApiInfo::type.tp_alloc(&ApiInfo::type, 0);
  if (hint_type == nullptr) {
    return nullptr;
  }
  hint_type->api_info = &node_attr.api;
  Py_IncRef((PyObject *)hint_type);
  return (PyObject *)hint_type;
}

PyGetSetDef ApiInfo::GetSetters[] = {
    {"compute_type", ApiInfo::get, ApiInfo::set, "Compute type.", nullptr}, {NULL} /* Sentinel */
};

PyTypeObject ApiInfo::type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

class SchedInfo {
 public:
  struct Object {
    PyObject_HEAD ge::SchedInfo *sched_info;
  };
  static PyTypeObject type;
  static PyGetSetDef GetSetters[];
  static void Dealloc(PyObject *self);
  static PyObject *get_axis(PyObject *self, void *closure);
  static int set_axis(PyObject *self, PyObject *value, void *closure);

  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr);
};

void SchedInfo::Dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}

PyObject *SchedInfo::get_axis(PyObject *self, void *closure) {
  auto sched_info = (SchedInfo::Object *)self;
  if (sched_info->sched_info == nullptr) {
    PyErr_SetString(PyExc_ValueError, "sched attr has not been inited.");
    return nullptr;
  }
  auto axis = sched_info->sched_info->axis;
  auto list = PyList_New(axis.size());
  for (size_t i = 0UL; i < axis.size(); ++i) {
    PyList_SetItem(list, i, PyLong_FromLong(axis[i]));
  }

  return list;
}

int SchedInfo::set_axis(PyObject *self, PyObject *value, void *closure) {
  auto sched_info = (SchedInfo::Object *)self;
  if (sched_info->sched_info == nullptr) {
    PyErr_SetString(PyExc_ValueError, "sched attr has not been inited.");
    return -1;
  }
  if (!PyList_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "value must be a list");
    return -1;
  }
  sched_info->sched_info->axis.resize(PyList_Size(value));
  for (int i = 0; i < PyList_Size(value); ++i) {
    auto axis = (Axis::Object *)PyList_GetItem(value, i);
    if (!PyObject_IsInstance((PyObject *)axis, (PyObject *)&Axis::type)) {
      PyErr_Format(PyExc_ValueError, "axis on %d is not Axis type", i);
      return -1;
    }
    sched_info->sched_info->axis[i] = axis->id;
  }
  return 0;
}

PyObject *SchedInfo::FromAscNode(ge::AscNodeAttr &node_attr) {
  auto sched_info = (SchedInfo::Object *)SchedInfo::type.tp_alloc(&SchedInfo::type, 0);
  if (sched_info == nullptr) {
    return nullptr;
  }
  sched_info->sched_info = &node_attr.sched;
  Py_IncRef((PyObject *)sched_info);
  return (PyObject *)sched_info;
}

PyGetSetDef SchedInfo::GetSetters[] = {
    {"axis", SchedInfo::get_axis, SchedInfo::set_axis, "Axis of scheduler.", nullptr},
    {NULL} /* Sentinel */
};

PyTypeObject SchedInfo::type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};
template <typename OpType>
class IrAttr {
 public:
  struct Object {
    PyObject_HEAD ge::AscIrAttrDefBase *ir_attr;
  };

  // 每个 OpType 拥有独立的类型对象和属性列表
  struct TypeData {
    PyTypeObject type;
    std::vector<PyGetSetDef> getsetters;
  };

  static TypeData &GetTypeData();
  static void Dealloc(PyObject *self);
  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr, const char *op_type);
  using handler = std::function<void(std::vector<PyGetSetDef> &)>;
  static const std::map<std::string, handler> attr_handlers;
};

// 初始化 TypeData
template <typename OpType>
auto IrAttr<OpType>::GetTypeData() -> typename IrAttr<OpType>::TypeData& {
  static TypeData data = []() {
    TypeData d;
    d.type = {PyVarObject_HEAD_INIT(nullptr, 0)};
    d.getsetters = {{nullptr}};  // 初始哨兵
    return d;
  }();
  return data;
}

template <typename OpType>
PyObject *IrAttr<OpType>::FromAscNode(ge::AscNodeAttr &node_attr, const char *op_type) {
  auto &typedata = GetTypeData();
  auto &type = typedata.type;
  auto &getsetters = typedata.getsetters;

  getsetters.clear();
  type.tp_name = "IrAttr";
  type.tp_basicsize = sizeof(IrAttr::Object);
  type.tp_itemsize = 0;
  type.tp_dealloc = IrAttr::Dealloc;
  type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  type.tp_doc = "ir attrs.";
  auto handle_iter = attr_handlers.find(op_type);
  if (handle_iter != attr_handlers.end()) {
    handle_iter->second(getsetters);  // 填充当前 OpType 的属性
  }
  getsetters.push_back({nullptr});  // 重置哨兵
  type.tp_getset = getsetters.data();
  if (PyType_Ready(&type) < 0) {
    return nullptr;
  }
  auto ir_attr = ge::PtrToPtr<PyObject, IrAttr::Object>(type.tp_alloc(&type, 0));
  if (ir_attr == nullptr) {
    return nullptr;
  }

  if (node_attr.ir_attr == nullptr) {
    Py_DECREF(ir_attr);
    return nullptr;
  }

  ir_attr->ir_attr = node_attr.ir_attr.get();
  return reinterpret_cast<PyObject *>(ir_attr);
}

template <typename OpType>
void IrAttr<OpType>::Dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}
class AscNodeAttr {
 public:
  struct Object {
    PyObject_HEAD PyObject *api;  // ApiInfo
    PyObject *sched;              // OpsOperatorAttrSched
    PyObject *ir_attr;
  };

  static PyMemberDef members[];
  static PyTypeObject type;

  static void Dealloc(PyObject *self);
  template <typename OpType>
  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr, const char *op_type);
};

PyMemberDef AscNodeAttr::members[] = {{"api", T_OBJECT_EX, offsetof(Object, api), 0, nullptr},
                                      {"sched", T_OBJECT_EX, offsetof(Object, sched), 0, nullptr},
                                      {"ir_attr", T_OBJECT_EX, offsetof(Object, ir_attr), 0, nullptr},
                                      {nullptr}};

PyTypeObject AscNodeAttr::type = {PyVarObject_HEAD_INIT(nullptr, 0)};

void AscNodeAttr::Dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->sched);
  Py_XDECREF(self_->api);
  Py_XDECREF(self_->ir_attr);
  Py_TYPE(self)->tp_free(self);
}
template <typename OpType>
PyObject *AscNodeAttr::FromAscNode(ge::AscNodeAttr &node_attr, const char *op_type) {
  auto attr = (AscNodeAttr::Object *)AscNodeAttr::type.tp_alloc(&AscNodeAttr::type, 0);
  if (attr == nullptr) {
    return nullptr;
  }

  attr->api = ApiInfo::FromAscNode(node_attr);
  attr->sched = SchedInfo::FromAscNode(node_attr);
  attr->ir_attr = IrAttr<OpType>::FromAscNode(node_attr, op_type);
  Py_IncRef((PyObject *)attr);
  return (PyObject *)attr;
}
}  // namespace pyascir

/** OpsOperator and input/output */
namespace pyascir {
template <typename OpType, const char *attr_name = nullptr>
class OpsOperatorIrAttr {
 public:
  static int _setter(PyObject *self, PyObject *value, void *closure);
  static PyObject *_getter(PyObject *self, void *closure);
};

template <typename Optype>
class OpsOperatorIrAttrHandle {
 public:
  static void RegHandle(std::vector<PyGetSetDef> &getsetters);
};

class OpsOperatorInput {
 public:
  static int _setter(PyObject *self, PyObject *value, void *closure);
  static int _setter_list(PyObject *self, PyObject *value, void *closure);
};

class OpsOperatorOutput {
 public:
  struct Object {
    PyObject_HEAD ge::AscTensorAttr *attr_holder;
    int index;
    ge::Operator *op;
  };

  static PyGetSetDef GetSetters[];
  static PyTypeObject type;
  static void Dealloc(PyObject *self);
  static PyObject *FromOp(int index, ge::Operator *op, ge::AscTensorAttr &tensor_attr);
  static PyMemberDef CreateMember(const char *name, Py_ssize_t offset);

  static PyObject *GetDtype(PyObject *self, void *closure);
  static int SetDtype(PyObject *self, PyObject *value, void *closure);
  static PyObject *GetAxis(PyObject *self, void *closure);
  static int SetAxis(PyObject *self, PyObject *value, void *closure);
  static PyObject *GetStrides(PyObject *self, void *closure);
  static int SetStrides(PyObject *self, PyObject *value, void *closure);
  static PyObject *GetRepeats(PyObject *self, void *closure);
  static int SetRepeats(PyObject *self, PyObject *value, void *closure);
};

PyGetSetDef OpsOperatorOutput::GetSetters[] = {
    {"axis", (getter)OpsOperatorOutput::GetAxis, (setter)OpsOperatorOutput::SetAxis, "Axis"},
    {"size", (getter)OpsOperatorOutput::GetRepeats, (setter)OpsOperatorOutput::SetRepeats, "Size along each axis."},
    {"strides", (getter)OpsOperatorOutput::GetStrides, (setter)OpsOperatorOutput::SetStrides,
     "Stride along each axis."},
    {"dtype", (getter)OpsOperatorOutput::GetDtype, (setter)OpsOperatorOutput::SetDtype, "Data type"},
    {nullptr} /* Sentinel */
};

PyTypeObject OpsOperatorOutput::type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

void OpsOperatorOutput::Dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}

int OpsOperatorOutput::SetDtype(PyObject *self, PyObject *value, void *closure) {
  auto dtype = PyLong_AsLong(value);
  auto self_ = (OpsOperatorOutput::Object *)self;
  if (self_->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return -1;
  }
  self_->attr_holder->dtype = (ge::DataType)dtype;
  return 0;
}

PyObject *OpsOperatorOutput::GetDtype(PyObject *self, void *closure) {
  auto self_ = (OpsOperatorOutput::Object *)self;
  if (self_->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return nullptr;
  }
  auto dtype = self_->attr_holder->dtype;

  return PyLong_FromLong((ge::DataType)dtype);
}

PyObject *OpsOperatorOutput::GetAxis(PyObject *self, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return nullptr;
  }
  auto axis = operator_output->attr_holder->axis;
  auto list = PyList_New(axis.size());
  for (size_t i = 0UL; i < axis.size(); ++i) {
    PyList_SetItem(list, i, PyLong_FromLong(axis[i]));
  }

  return list;
}

int OpsOperatorOutput::SetAxis(PyObject *self, PyObject *value, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return -1;
  }
  if (!PyList_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "value must be a list");
    return -1;
  }
  operator_output->attr_holder->axis.resize(PyList_Size(value));
  for (int i = 0; i < PyList_Size(value); ++i) {
    auto axis = (Axis::Object *)PyList_GetItem(value, i);
    if (!PyObject_IsInstance((PyObject *)axis, (PyObject *)&Axis::type)) {
      PyErr_Format(PyExc_ValueError, "axis on %d is not Axis type", i);
      return -1;
    }
    operator_output->attr_holder->axis[i] = axis->id;
  }
  return 0;
}

PyObject *OpsOperatorOutput::GetStrides(PyObject *self, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return nullptr;
  }
  auto strides = operator_output->attr_holder->strides;
  auto list = PyList_New(strides.size());
  for (size_t i = 0UL; i < strides.size(); ++i) {
    PyList_SetItem(list, i, SizeExpr::FromSizeExpr(strides[i]));
  }
  return list;
}

int OpsOperatorOutput::SetStrides(PyObject *self, PyObject *value, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return -1;
  }
  if (!PyList_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "value must be a list");
    return -1;
  }
  operator_output->attr_holder->strides.clear();
  for (int i = 0; i < PyList_Size(value); ++i) {
    auto strides = PyList_GetItem(value, i);
    if (!PyObject_IsInstance((PyObject *)strides, (PyObject *)&SizeExpr::type) && !PyLong_Check(strides)) {
      PyErr_Format(PyExc_ValueError, "strides on %d is not SizeExpr or long type.", i);
      return -1;
    }
    operator_output->attr_holder->strides.push_back(SizeExpr::AsSizeExpr(strides));
  }
  return 0;
}

PyObject *OpsOperatorOutput::GetRepeats(PyObject *self, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return nullptr;
  }
  auto repeats = operator_output->attr_holder->repeats;
  auto list = PyList_New(repeats.size());
  for (size_t i = 0UL; i < repeats.size(); ++i) {
    PyList_SetItem(list, i, SizeExpr::FromSizeExpr(repeats[i]));
  }
  return list;
}

int OpsOperatorOutput::SetRepeats(PyObject *self, PyObject *value, void *closure) {
  auto operator_output = (OpsOperatorOutput::Object *)self;
  if (operator_output->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return -1;
  }
  if (!PyList_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "value must be a list");
    return -1;
  }
  operator_output->attr_holder->repeats.clear();
  for (int i = 0; i < PyList_Size(value); ++i) {
    auto repeats = PyList_GetItem(value, i);
    if (!PyObject_IsInstance((PyObject *)repeats, (PyObject *)&SizeExpr::type) && !PyLong_Check(repeats)) {
      PyErr_Format(PyExc_ValueError, "strides on %d is not SizeExpr or long type.", i);
      return -1;
    }
    operator_output->attr_holder->repeats.push_back(SizeExpr::AsSizeExpr(repeats));
  }
  return 0;
}

PyObject *OpsOperatorOutput::FromOp(int index, ge::Operator *op, ge::AscTensorAttr &tensor_attr) {
  auto self = (OpsOperatorOutput::Object *)OpsOperatorOutput::type.tp_alloc(&OpsOperatorOutput::type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*op);
  auto output_desc = op_desc->MutableOutputDesc(index);
  self->attr_holder = &tensor_attr;

  self->op = op;
  self->index = index;
  Py_IncRef((PyObject *)self);
  return (PyObject *)self;
}

PyMemberDef OpsOperatorOutput::CreateMember(const char *name, Py_ssize_t offset) {
  return {name, T_OBJECT_EX, offset, 0, nullptr};
}

struct OpsOperatorTypeObject {
 public:
  std::string op_type;
  std::vector<std::pair<std::string, ge::IrInputType>> input_defs;
  std::vector<std::pair<std::string, ge::IrOutputType>> output_defs;

  newfunc tp_new;
  initproc tp_init;
  destructor tp_dealloc;

  Py_ssize_t object_size;
  Py_ssize_t member_attr_offset;
  Py_ssize_t member_input_output_offset;

 public:
  void InitPyType();

  /**
   * Get PyType
   * @warning Init before get
   */
  PyTypeObject &GetPyType();
  static OpsOperatorTypeObject &GetOpsType(PyTypeObject *type);
 private:
  PyTypeObject pytype;
  std::vector<PyMemberDef> members;
  std::vector<PyMethodDef> methods;
  std::vector<PyGetSetDef> getsetters;
};

template <typename OpType>
class OpsOperator {
 public:
  struct Object {
    Operator::Object op_base;
    OpType *op;
    int input_output_num;

    PyObject *attr;  // AscNodeAttr
    PyObject *input_outputs[1];
  };

  static void OpsOperator_dealloc(PyObject *self_pyobject) {
    auto self = (Object *)self_pyobject;
    delete self->op;
    self->op_base.op = nullptr;
    Operator::Dealloc((PyObject *)self);
  }

  static PyObject *OpsOperator_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    auto self = (Object *)Operator::New(type, args, kwargs);
    if (self == nullptr) {
      return nullptr;
    }

    self->attr = Py_None;
    self->input_output_num = 0;
    self->op_base.op = nullptr;

    return (PyObject *)self;
  }

  static int OpsOperator_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
    char *name;
    PyObject *graph_object{nullptr};
    if (!PyArg_ParseTuple(args, "s|O", &name, &graph_object)) {
      return -1;
    }

    auto op = new OpType(name);
    if (op == nullptr) {
      return -1;
    }

    auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self_pyobject));
    // Ascir only need start node to pass graph as in_param
    if (ops_type.input_defs.empty()) {
      if ((graph_object == nullptr) || !PyObject_IsInstance(graph_object, (PyObject *)&pyascir::HintGraph::type)) {
        PyErr_SetString(PyExc_TypeError, "The start node requires the graph to be passed in as an input parameter.");
        return -1;
      }
      auto graph = (pyascir::HintGraph::Object *)graph_object;
      if (graph->graph == nullptr) {
        PyErr_SetString(PyExc_TypeError, "The input param graph is nullptr.");
        return -1;
      }
      graph->graph->AddNode(*op);
    }
    auto self = (Object *)self_pyobject;
    self->op_base.name = PyUnicode_FromString(name);
    ge::AscendString op_type;
    if (op->GetOpType(op_type)) {
      PyErr_SetString(PyExc_TypeError, "Get op_type failed.");
      return -1;
    }
    self->op_base.type = PyUnicode_FromString(op_type.GetString());
    self->op_base.op = op;
    self->op = op;
    self->attr = AscNodeAttr::FromAscNode<OpType>(op->attr, op_type.GetString());;

    for (int i = 0; i < op->GetOutputsSize(); ++i) {
      auto &attr_group = ge::AscTensorAttr::GetTensorAttr(op, i);
      auto output = OpsOperatorOutput::FromOp(i, op, attr_group);
      if (output == nullptr) {
        return -1;
      }
      self->input_outputs[self->input_output_num++] = output;
    }

    return 0;
  }

  static OpsOperatorTypeObject CreateTypeObject() {
    OpsOperatorTypeObject ops_type;

    ops_type.member_attr_offset = offsetof(OpsOperator<OpType>::Object, attr);
    ops_type.member_input_output_offset = offsetof(OpsOperator<OpType>::Object, input_outputs);

    OpType sample_op("sample");
    auto sample_op_desc = ge::OpDescUtils::GetOpDescFromOperator(sample_op);
    ops_type.input_defs = sample_op_desc->GetIrInputs();
    ops_type.output_defs = sample_op_desc->GetIrOutputs();

    ops_type.op_type = sample_op_desc->GetType();
    ops_type.object_size = sizeof(OpsOperator<OpType>::Object);
    ops_type.tp_new = OpsOperator_new;
    ops_type.tp_init = OpsOperator_init;
    ops_type.tp_dealloc = OpsOperator_dealloc;

    return ops_type;
  }
};

int OpsOperatorInput::_setter(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);

  if (PyObject_IsInstance(value, (PyObject *)&Operator::type)) {
    auto op = (Operator::Object *)value;
    ge::LinkByIrIndex( *op->op, 0, *self_->op, index);
    return 0;
  } else if (PyObject_IsInstance(value, (PyObject *)&OpsOperatorOutput::type)) {
    auto output = (OpsOperatorOutput::Object *)value;
    ge::LinkByIrIndex(*output->op, output->index, *self_->op, index);
    return 0;
  } else {
    return -1;
  }
  return 0;
}

int OpsOperatorInput::_setter_list(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int ir_index = PyLong_AsLong((PyObject *)closure);
  uint32_t dynamic_num = PyList_Size(value);
  ge::SetDynamicInputNumByIrIndex(*self_->op, ir_index, dynamic_num);
  for (uint32_t i = 0U; i < dynamic_num; ++i) {
    auto item = PyList_GetItem(value, i);
    if (PyObject_IsInstance(item, (PyObject *)&Operator::type)) {
      auto op = (Operator::Object *)item;
      ge::LinkByIrIndex(*op->op, 0, *self_->op, ir_index, i);
    } else if (PyObject_IsInstance(item, (PyObject *)&OpsOperatorOutput::type)) {
      auto output = (OpsOperatorOutput::Object *)item;
      ge::LinkByIrIndex(*output->op, output->index, *self_->op, ir_index, i);
    } else {
      PyErr_SetString(PyExc_TypeError, "Input Type is invalid.");
      return -1;
    }
  }
  return 0;
}

template <typename OpType, typename AttrDefType>
auto GetValidatedIrAttr(PyObject *self, const char *attr_type_name) -> AttrDefType* {
  auto ir_attr_obj = reinterpret_cast<typename IrAttr<OpType>::Object *>(self);
  PY_ASSERT(ir_attr_obj != nullptr, "Inner error, has no ir attr", "");
  auto target_attr = dynamic_cast<AttrDefType *>(ir_attr_obj->ir_attr);
  PY_ASSERT(target_attr != nullptr, "Inner error, ir attr type is not %s", attr_type_name);
  return target_attr;
}

#define DEFINE_IR_ATTR_ACCESSORS(OpType, AttrType, AttrName, ValueType, CheckFunc, ConvFunc, ReverseConvFunc,       \
                                 SetMethod, GetMethod)                                                              \
  template <>                                                                                                       \
  PyObject *OpsOperatorIrAttr<ge::ascir_op::OpType, AttrName##_attr>::_getter(PyObject *self, void *closure) {      \
    (void)closure;                                                                                                  \
    auto *attr = GetValidatedIrAttr<ge::ascir_op::OpType, ge::ascir_op::OpType::AttrType>(self, #AttrType);         \
    ValueType v;                                                                                                    \
    return attr ? (attr->GetMethod(v), ConvFunc(v)) : nullptr;                                                      \
  }                                                                                                                 \
  template <>                                                                                                       \
  int OpsOperatorIrAttr<ge::ascir_op::OpType, AttrName##_attr>::_setter(PyObject *self, PyObject *value, void *c) { \
    if (!CheckFunc(value)) {                                                                                        \
      PyErr_Format(PyExc_TypeError, "%s attr %s expected %s", #OpType, AttrName##_attr, #ValueType);                \
      return -1;                                                                                                    \
    }                                                                                                               \
    auto *attr = GetValidatedIrAttr<ge::ascir_op::OpType, ge::ascir_op::OpType::AttrType>(self, #AttrType);         \
    return attr ? (attr->SetMethod(ReverseConvFunc(value)), 0) : -1;                                                \
  }

DEFINE_IR_ATTR_ACCESSORS(Data, AscDataIrAttrDef, index, int64_t, PyLong_Check, PyLong_FromLong, PyLong_AsLong, SetIndex,
                         GetIndex)
DEFINE_IR_ATTR_ACCESSORS(Output, AscOutputIrAttrDef, index, int64_t, PyLong_Check, PyLong_FromLong, PyLong_AsLong,
                         SetIndex, GetIndex)
DEFINE_IR_ATTR_ACCESSORS(IndexExpr, AscIndexExprIrAttrDef, expr, int64_t, PyLong_Check, PyLong_FromLong, PyLong_AsLong,
                         SetExpr, GetExpr)

DEFINE_IR_ATTR_ACCESSORS(
    Scalar, AscScalarIrAttrDef, value, std::string, PyUnicode_Check,
    [](const std::string &str) { return PyUnicode_FromString(str.c_str()); }, PyUnicode_AsUTF8, SetValue, GetValue)

DEFINE_IR_ATTR_ACCESSORS(
    Load, AscLoadIrAttrDef, offset, std::string, PyUnicode_Check,
    [](const std::string &str) { return PyUnicode_FromString(str.c_str()); }, PyUnicode_AsUTF8, SetOffset, GetOffset)

DEFINE_IR_ATTR_ACCESSORS(
    Store, AscStoreIrAttrDef, offset, std::string, PyUnicode_Check,
    [](const std::string &str) { return PyUnicode_FromString(str.c_str()); }, PyUnicode_AsUTF8, SetOffset, GetOffset)

template <typename OpType, auto... Attrs>
struct AutoRegAttrHandle {
  static_assert(sizeof...(Attrs) > 0, "at least one attr is needed");
};

template <typename OpType, auto Attr>
struct AutoRegAttrHandle<OpType, Attr> {
  static void RegHandle(std::vector<PyGetSetDef> &getsetters) {
    getsetters.push_back({Attr, (getter)OpsOperatorIrAttr<OpType, Attr>::_getter,
                          (setter)OpsOperatorIrAttr<OpType, Attr>::_setter, "", nullptr});
  }
};
// 支持后续可能出现的一个op有多个属性的情况
template <typename OpType, auto Attr, auto... Attrs>
struct AutoRegAttrHandle<OpType, Attr, Attrs...> {
  static void RegHandle(std::vector<PyGetSetDef> &getsetters) {
    AutoRegAttrHandle<OpType, Attr>::RegHandle(getsetters);
    AutoRegAttrHandle<OpType, Attrs...>::RegHandle(getsetters);
  }
};

template <typename OpType>
const std::map<std::string, typename IrAttr<OpType>::handler> IrAttr<OpType>::attr_handlers = {
    {"Data", AutoRegAttrHandle<ge::ascir_op::Data, index_attr>::RegHandle},
    {"Scalar", AutoRegAttrHandle<ge::ascir_op::Scalar, value_attr>::RegHandle},
    {"IndexExpr", AutoRegAttrHandle<ge::ascir_op::IndexExpr, expr_attr>::RegHandle},
    {"Output", AutoRegAttrHandle<ge::ascir_op::Output, index_attr>::RegHandle},
    {"Load", AutoRegAttrHandle<ge::ascir_op::Load, offset_attr>::RegHandle},
    {"Store", AutoRegAttrHandle<ge::ascir_op::Store, offset_attr>::RegHandle},
};
PyTypeObject &OpsOperatorTypeObject::GetPyType() {
  return pytype;
}

OpsOperatorTypeObject &OpsOperatorTypeObject::GetOpsType(PyTypeObject *type) {
  return *(OpsOperatorTypeObject *)(((char *)type) - offsetof(OpsOperatorTypeObject, pytype));
}

void OpsOperatorTypeObject::InitPyType() {
  members.push_back({"attr", T_OBJECT_EX, member_attr_offset, 0, "Operator attributes."});
  for (uint32_t i = 0U; i < output_defs.size(); ++i) {
    members.push_back(OpsOperatorOutput::CreateMember(output_defs[i].first.c_str(),
                                                      member_input_output_offset + i * sizeof(PyObject *)));
  }

  for (uint32_t i = 0U; i < input_defs.size(); ++i) {
    if (input_defs[i].second == ge::IrInputType::kIrInputDynamic) {
      getsetters.push_back(
          {input_defs[i].first.c_str(), nullptr, (setter)OpsOperatorInput::_setter_list, "", PyLong_FromLong(i)});
    } else {
      getsetters.push_back(
          {input_defs[i].first.c_str(), nullptr, (setter)OpsOperatorInput::_setter, "", PyLong_FromLong(i)});
    }
  }
  methods.push_back({nullptr});
  members.push_back({nullptr});
  getsetters.push_back({nullptr});

  this->pytype = {PyVarObject_HEAD_INIT(nullptr, 0)};
  pytype.tp_name = op_type.c_str();
  pytype.tp_doc = op_type.c_str();
  pytype.tp_base = &Operator::type;
  pytype.tp_basicsize = object_size + output_defs.size() * sizeof(PyObject *);
  pytype.tp_itemsize = 0;
  pytype.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  pytype.tp_new = tp_new;
  pytype.tp_init = tp_init;
  pytype.tp_dealloc = tp_dealloc;
  pytype.tp_members = members.data();
  pytype.tp_methods = methods.data();
  pytype.tp_getset = getsetters.data();
}

}  // namespace pyascir

static PyModuleDef GraphModule = {
    PyModuleDef_HEAD_INIT,
    "graph",
    "Graph module",
    -1,
};

PyMODINIT_FUNC PyInit_graph(void) {
  PyObject *m;

  pyautofuse_type_init();
  pyascir_type_init();
  pyascir_types_type_init();

  m = PyModule_Create(&GraphModule);
  if (m == NULL) {
    return NULL;
  }
  return m;
}

static PyObject *UtilsDebugStr(PyObject *self_pyobject, PyObject *args) {
  PyObject *graph_object;
  if (!PyArg_ParseTuple(args, "O!", &pyascir::HintGraph::type, &graph_object)) {
    return PyErr_Format(PyExc_TypeError, "Argument must be a HintGraph object");
  }

  auto graph = (pyascir::HintGraph::Object *)graph_object;
  auto debug_str = ascir::utils::DebugStr(*graph->graph);
  return PyUnicode_FromString(debug_str.c_str());
}

static PyObject *UtilsDumpGraph(PyObject *self_pyobject, PyObject *args) {
  Py_RETURN_NONE;
}

static PyMethodDef UtilsMethods[] = {{"debug_str", (PyCFunction)UtilsDebugStr, METH_VARARGS, "Get graph debug string"},
                                     {"dump", (PyCFunction)UtilsDumpGraph, METH_VARARGS, "Dump graph"},
                                     {"deserialize", (PyCFunction)pyascir::UtilsDeserialize, METH_VARARGS, "info deserialize"},
                                     {NULL}};

static PyModuleDef UtilsModule = {
    PyModuleDef_HEAD_INIT, "utils", "Utils module", -1, UtilsMethods,
};

static PyModuleDef OpsModule = {
    PyModuleDef_HEAD_INIT,
    "ops",
    "Operators that ASCIR supports",
    -1,
};

static PyModuleDef AscirModule = {
    PyModuleDef_HEAD_INIT,
    "ascir",
    "AscendC IR",
    -1,
};

static PyModuleDef DtypesModule = {
    PyModuleDef_HEAD_INIT,
    "dtypes",
    "Data types",
    -1,
};

static int OpsModule_init(PyObject *ascir_module) {
  auto module_types = std::vector{
      std::pair{"SizeExpr", &pyascir::SizeExpr::type},
      std::pair{"Axis", &pyascir::Axis::type},
      std::pair{"OperatorOutput", &pyascir::OpsOperatorOutput::type},
      std::pair{"AscNodeAttr", &pyascir::AscNodeAttr::type},
      std::pair{"ApiInfo", &pyascir::ApiInfo::type},
      std::pair{"SchedInfo", &pyascir::SchedInfo::type},
      std::pair{"Operator", &pyascir::Operator::type},
      std::pair{"HintGraph", &pyascir::HintGraph::type},
      std::pair{"HintComputeGraph", &pyascir::HintComputeGraph::type},
      std::pair{"ShapeInfo", &pyascir::ShapeInfo::type},
      std::pair{"ScheduleResult", &pyascir::ScheduleResult::type},
  };
  for (auto [name, type] : module_types) {
    if (PyType_Ready(type) < 0) {
      return -1;
    }
    Py_INCREF(type);
    PyModule_AddObject(ascir_module, name, (PyObject *)type);
  }

  return 0;
}

static pyascir::OpsOperatorTypeObject OpsOperators[] = {
    pyascir::OpsOperator<ge::ascir_op::Data>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Scalar>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Workspace>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Output>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::IndexExpr>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Load>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Broadcast>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Store>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Cast>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Abs>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Exp>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Sqrt>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Rsqrt>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Neg>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Relu>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Reciprocal>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Erf>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Sign>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Tanh>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Isnan>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Max>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Any>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::All>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Sum>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Min>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Mean>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Prod>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Ge>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Ne>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Eq>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Gt>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Le>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Muls>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Add>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Sub>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Div>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Mul>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::TrueDiv>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Minimum>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Maximum>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::LogicalOr>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::LogicalNot>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::LogicalAnd>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Dropout>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Select>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Sigmoid>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Concat>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::Where>::CreateTypeObject(),
    pyascir::OpsOperator<ge::ascir_op::ZerosLike>::CreateTypeObject(),
};

void pyascir_type_init() {
  using namespace pyascir;
  // ApiInfo::type
  ApiInfo::type.tp_name = "ApiInfo";
  ApiInfo::type.tp_basicsize = sizeof(ApiInfo::Object);
  ApiInfo::type.tp_itemsize = 0;
  ApiInfo::type.tp_dealloc = ApiInfo::Dealloc;
  ApiInfo::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ApiInfo::type.tp_doc = "Api compute type attrs.";
  ApiInfo::type.tp_methods = nullptr;
  ApiInfo::type.tp_members = nullptr;
  ApiInfo::type.tp_getset = ApiInfo::GetSetters;
  ApiInfo::type.tp_init = nullptr;
  ApiInfo::type.tp_new = nullptr;
  // SchedInfo::type
  SchedInfo::type.tp_name = "SchedInfo";
  SchedInfo::type.tp_basicsize = sizeof(SchedInfo::Object);
  SchedInfo::type.tp_itemsize = 0;
  SchedInfo::type.tp_dealloc = SchedInfo::Dealloc;
  SchedInfo::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  SchedInfo::type.tp_doc = "Scheduled info attrs.";
  SchedInfo::type.tp_methods = nullptr;
  SchedInfo::type.tp_members = nullptr;
  SchedInfo::type.tp_getset = SchedInfo::GetSetters;
  SchedInfo::type.tp_init = nullptr;
  SchedInfo::type.tp_new = nullptr;
  // AscNodeAttr::type
  AscNodeAttr::type.tp_name = "AscNodeAttr";
  AscNodeAttr::type.tp_basicsize = sizeof(AscNodeAttr::Object);
  AscNodeAttr::type.tp_itemsize = 0;
  AscNodeAttr::type.tp_dealloc = AscNodeAttr::Dealloc;
  AscNodeAttr::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  AscNodeAttr::type.tp_doc = "Node attributes.";
  AscNodeAttr::type.tp_methods = nullptr;
  AscNodeAttr::type.tp_members = AscNodeAttr::members;
  AscNodeAttr::type.tp_init = nullptr;
  AscNodeAttr::type.tp_new = nullptr;
  // OpsOperatorOutput::type
  OpsOperatorOutput::type.tp_name = "OpsOperatorOutput";
  OpsOperatorOutput::type.tp_basicsize = sizeof(OpsOperatorOutput::Object);
  OpsOperatorOutput::type.tp_itemsize = 0;
  OpsOperatorOutput::type.tp_dealloc = OpsOperatorOutput::Dealloc;
  OpsOperatorOutput::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  OpsOperatorOutput::type.tp_getset = OpsOperatorOutput::GetSetters;
}

PyMODINIT_FUNC PyInit_ascir(void) {
  pyautofuse_type_init();
  pyascir_type_init();
  pyascir_types_type_init();

  PyObject *ascir_module = PyModule_Create(&AscirModule);
  if (ascir_module == NULL) {
    return nullptr;
  }

  PyObject *dtypes_module = PyModule_Create(&DtypesModule);
  if (dtypes_module == NULL) {
    return nullptr;
  }

  for (auto entry : dtype_entries) {
    PyModule_AddObject(dtypes_module, entry.py_name, PyLong_FromLong(entry.dtype_value));
  }
  PyModule_AddObject(ascir_module, "dtypes", dtypes_module);

  if (OpsModule_init(ascir_module) < 0) {
    return nullptr;
  }

  static auto utils_module = PyModule_Create(&UtilsModule);
  if (utils_module == nullptr) {
    return nullptr;
  }

  PyModule_AddObject(ascir_module, "utils", utils_module);

  static auto ops_module = PyModule_Create(&OpsModule);
  if (ops_module == nullptr) {
    return nullptr;
  }

  for (auto &type : OpsOperators) {
    type.InitPyType();
    if (PyType_Ready(&type.GetPyType()) < 0) {
      return nullptr;
    }
    Py_INCREF(&type.GetPyType());
    PyModule_AddObject(ops_module, type.op_type.c_str(), (PyObject *)&type.GetPyType());
  }

  PyModule_AddObject(ascir_module, "ops", ops_module);
  return ascir_module;
}
