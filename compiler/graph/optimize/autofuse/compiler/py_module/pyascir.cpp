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
#include "graph_utils_ex.h"
#include "pyascir_common_utils.h"
#include "pyascir_types.h"
#include "ascgen_log.h"

/** OpsOperatorAttr include sched api */
namespace pyascir {
class ApiInfo {
 public:
  struct Object {
    PyObject_HEAD ge::ApiInfo *api_info;
  };
  static PyTypeObject Type;
  static PyGetSetDef GetSetters[];
  static void _dealloc(PyObject *self);
  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr);
  static PyObject *get(PyObject *self, void *closure);
  static int set(PyObject *self, PyObject *value, void *closure);
};

void ApiInfo::_dealloc(PyObject *self) {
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
  auto hint_type = (ApiInfo::Object *)ApiInfo::Type.tp_alloc(&ApiInfo::Type, 0);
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

PyTypeObject ApiInfo::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

class SchedInfo {
 public:
  struct Object {
    PyObject_HEAD ge::SchedInfo *sched_info;
  };
  static PyTypeObject Type;
  static PyGetSetDef GetSetters[];
  static void _dealloc(PyObject *self);
  static PyObject *get_axis(PyObject *self, void *closure);
  static int set_axis(PyObject *self, PyObject *value, void *closure);

  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr);
};

void SchedInfo::_dealloc(PyObject *self) {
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
    if (!PyObject_IsInstance((PyObject *)axis, (PyObject *)&Axis::Type)) {
      PyErr_Format(PyExc_ValueError, "axis on %d is not Axis type", i);
      return -1;
    }
    sched_info->sched_info->axis[i] = axis->id;
  }
  return 0;
}

PyObject *SchedInfo::FromAscNode(ge::AscNodeAttr &node_attr) {
  auto sched_info = (SchedInfo::Object *)SchedInfo::Type.tp_alloc(&SchedInfo::Type, 0);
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

PyTypeObject SchedInfo::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

class AscNodeAttr {
 public:
  struct Object {
    PyObject_HEAD PyObject *api;  // ApiInfo
    PyObject *sched;               // OpsOperatorAttrSched
  };

  static PyMemberDef Members[];
  static PyTypeObject Type;

  static void _dealloc(PyObject *self);
  static PyObject *FromAscNode(ge::AscNodeAttr &node_attr);
};

PyMemberDef AscNodeAttr::Members[] = {{"api", T_OBJECT_EX, offsetof(Object, api), 0, nullptr},
                                      {"sched", T_OBJECT_EX, offsetof(Object, sched), 0, nullptr},
                                      {nullptr}};

PyTypeObject AscNodeAttr::Type = {PyVarObject_HEAD_INIT(nullptr, 0)};

void AscNodeAttr::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->sched);
  Py_XDECREF(self_->api);
  Py_TYPE(self)->tp_free(self);
}

PyObject *AscNodeAttr::FromAscNode(ge::AscNodeAttr &node_attr) {
  auto attr = (AscNodeAttr::Object *)AscNodeAttr::Type.tp_alloc(&AscNodeAttr::Type, 0);
  if (attr == nullptr) {
    return nullptr;
  }

  attr->api = ApiInfo::FromAscNode(node_attr);
  attr->sched = SchedInfo::FromAscNode(node_attr);

  Py_IncRef((PyObject *)attr);
  return (PyObject *)attr;
}
}  // namespace pyascir

/** OpsOperator and input/output */
namespace pyascir {
template <typename AttrType>
class OpsOperatorIrAttr {
 public:
  static int _setter(PyObject *self, PyObject *value, void *closure);
  static PyObject *_getter(PyObject *self, void *closure);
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
  static PyTypeObject Type;
  static void _dealloc(PyObject *self);
  static PyObject *FromOp(int index, ge::Operator *op, ge::AscTensorAttr &tensor_attr);
  static PyMemberDef CreateMember(const char *name, Py_ssize_t offset);

  static PyObject *_get_dtype(PyObject *self, void *closure);
  static int SetDtype(PyObject *self, PyObject *value, void *closure);
  static PyObject *_get_axis(PyObject *self, void *closure);
  static int _set_axis(PyObject *self, PyObject *value, void *closure);
  static PyObject *_get_strides(PyObject *self, void *closure);
  static int _set_strides(PyObject *self, PyObject *value, void *closure);
  static PyObject *_get_repeats(PyObject *self, void *closure);
  static int _set_repeats(PyObject *self, PyObject *value, void *closure);
};

PyGetSetDef OpsOperatorOutput::GetSetters[] = {
    {"axis", (getter)OpsOperatorOutput::_get_axis, (setter)OpsOperatorOutput::_set_axis, "Axis"},
    {"size", (getter)OpsOperatorOutput::_get_repeats, (setter)OpsOperatorOutput::_set_repeats, "Size along each axis."},
    {"strides", (getter)OpsOperatorOutput::_get_strides, (setter)OpsOperatorOutput::_set_strides,
     "Stride along each axis."},
    {"dtype", (getter)OpsOperatorOutput::_get_dtype, (setter)OpsOperatorOutput::SetDtype, "Data type"},
    {nullptr} /* Sentinel */
};

PyTypeObject OpsOperatorOutput::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

void OpsOperatorOutput::_dealloc(PyObject *self) {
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

PyObject *OpsOperatorOutput::_get_dtype(PyObject *self, void *closure) {
  auto self_ = (OpsOperatorOutput::Object *)self;
  if (self_->attr_holder == nullptr) {
    PyErr_SetString(PyExc_ValueError, "tensor attr has not been inited.");
    return nullptr;
  }
  auto dtype = self_->attr_holder->dtype;

  return PyLong_FromLong((ge::DataType)dtype);
}

PyObject *OpsOperatorOutput::_get_axis(PyObject *self, void *closure) {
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

int OpsOperatorOutput::_set_axis(PyObject *self, PyObject *value, void *closure) {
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
    if (!PyObject_IsInstance((PyObject *)axis, (PyObject *)&Axis::Type)) {
      PyErr_Format(PyExc_ValueError, "axis on %d is not Axis type", i);
      return -1;
    }
    operator_output->attr_holder->axis[i] = axis->id;
  }
  return 0;
}

PyObject *OpsOperatorOutput::_get_strides(PyObject *self, void *closure) {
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

int OpsOperatorOutput::_set_strides(PyObject *self, PyObject *value, void *closure) {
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
    if (!PyObject_IsInstance((PyObject *)strides, (PyObject *)&SizeExpr::Type) && !PyLong_Check(strides)) {
      PyErr_Format(PyExc_ValueError, "strides on %d is not SizeExpr or long type.", i);
      return -1;
    }
    operator_output->attr_holder->strides.push_back(SizeExpr::AsSizeExpr(strides));
  }
  return 0;
}

PyObject *OpsOperatorOutput::_get_repeats(PyObject *self, void *closure) {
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

int OpsOperatorOutput::_set_repeats(PyObject *self, PyObject *value, void *closure) {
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
    if (!PyObject_IsInstance((PyObject *)repeats, (PyObject *)&SizeExpr::Type) && !PyLong_Check(repeats)) {
      PyErr_Format(PyExc_ValueError, "strides on %d is not SizeExpr or long type.", i);
      return -1;
    }
    operator_output->attr_holder->repeats.push_back(SizeExpr::AsSizeExpr(repeats));
  }
  return 0;
}

PyObject *OpsOperatorOutput::FromOp(int index, ge::Operator *op, ge::AscTensorAttr &tensor_attr) {
  auto self = (OpsOperatorOutput::Object *)OpsOperatorOutput::Type.tp_alloc(&OpsOperatorOutput::Type, 0);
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
  std::vector<string> ir_attr_names;
  std::vector<string> ir_attr_types;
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
  static const map<std::string, setter> attr_setters;
  static const map<std::string, getter> attr_getters;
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
    Operator::_dealloc((PyObject *)self);
  }

  static PyObject *OpsOperator_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    auto self = (Object *)Operator::_new(type, args, kwargs);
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
      if ((graph_object == nullptr) || !PyObject_IsInstance(graph_object, (PyObject *)&pyascir::HintGraph::Type)) {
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

    auto attr = AscNodeAttr::FromAscNode(op->attr);
    if (attr == nullptr) {
      delete op;
      return -1;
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
    self->attr = attr;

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
    std::map<ge::AscendString, ge::AscendString> attr_name_types;
    sample_op.GetAllIrAttrNamesAndTypes(attr_name_types);
    for (auto [attr_name, attr_type] : attr_name_types) {
      ops_type.ir_attr_names.push_back(attr_name.GetString());
      ops_type.ir_attr_types.push_back(attr_type.GetString());
    }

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

  if (PyObject_IsInstance(value, (PyObject *)&Operator::Type)) {
    auto op = (Operator::Object *)value;
    ge::LinkByIrIndex( *op->op, 0, *self_->op, index);
    return 0;
  } else if (PyObject_IsInstance(value, (PyObject *)&OpsOperatorOutput::Type)) {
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
    if (PyObject_IsInstance(item, (PyObject *)&Operator::Type)) {
      auto op = (Operator::Object *)item;
      ge::LinkByIrIndex(*op->op, 0, *self_->op, ir_index, i);
    } else if (PyObject_IsInstance(item, (PyObject *)&OpsOperatorOutput::Type)) {
      auto output = (OpsOperatorOutput::Object *)item;
      ge::LinkByIrIndex(*output->op, output->index, *self_->op, ir_index, i);
    } else {
      PyErr_SetString(PyExc_TypeError, "Input Type is invalid.");
      return -1;
    }
  }
  return 0;
}

template <>
int OpsOperatorIrAttr<int>::_setter(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);

  if (!PyLong_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "Expected int");
    return -1;
  }

  int32_t int_value = PyLong_AsLong(value);

  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->SetAttr(ops_type.ir_attr_names[index].c_str(), int_value);
  return 0;
}

template <>
PyObject *OpsOperatorIrAttr<int>::_getter(PyObject *self, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);
  int32_t int_value;

  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->GetAttr(ops_type.ir_attr_names[index].c_str(), int_value);
  return PyLong_FromLong(int_value);
}

template <>
int OpsOperatorIrAttr<float>::_setter(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);

  float float_value;
  if (PyFloat_Check(value)) {
    float_value = PyFloat_AsDouble(value);
  } else if (PyUnicode_Check(value)) {
    auto float_obj = PyFloat_FromString(value);
    if (float_obj == nullptr) {
      PyErr_SetString(PyExc_TypeError, (string("Expected float, got ") + PyUnicode_AsUTF8(value)).c_str());
      return -1;
    }

    float_value = PyFloat_AsDouble(float_obj);
    Py_DECREF(float_obj);
  } else {
    PyErr_SetString(PyExc_TypeError, "Expected float or string");
    return -1;
  }

  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->SetAttr(ops_type.ir_attr_names[index].c_str(), float_value);
  return 0;
}

template <>
PyObject *OpsOperatorIrAttr<float>::_getter(PyObject *self, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);
  float float_value;

  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->GetAttr(ops_type.ir_attr_names[index].c_str(), float_value);
  return PyFloat_FromDouble(float_value);
}

template <>
int OpsOperatorIrAttr<std::string>::_setter(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);
  if (!PyUnicode_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "Expected string");
    return -1;
  }

  const char *str_value = PyUnicode_AsUTF8(value);
  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->SetAttr(ops_type.ir_attr_names[index], string(str_value));
  return 0;
}

template <>
PyObject *OpsOperatorIrAttr<std::string>::_getter(PyObject *self, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object *)self;
  int index = PyLong_AsLong((PyObject *)closure);
  string str_value;

  auto ops_type = OpsOperatorTypeObject::GetOpsType(Py_TYPE(self));
  self_->op->GetAttr(ops_type.ir_attr_names[index], str_value);
  return PyUnicode_FromString(str_value.c_str());
}

const map<string, setter> OpsOperatorTypeObject::attr_setters = {
    {"VT_INT", (setter)OpsOperatorIrAttr<int>::_setter},
    {"VT_FLOAT", (setter)OpsOperatorIrAttr<float>::_setter},
    {"VT_STRING", (setter)OpsOperatorIrAttr<std::string>::_setter},
};

const map<string, getter> OpsOperatorTypeObject::attr_getters = {
    {"VT_INT", (getter)OpsOperatorIrAttr<int>::_getter},
    {"VT_FLOAT", (getter)OpsOperatorIrAttr<float>::_getter},
    {"VT_STRING", (getter)OpsOperatorIrAttr<std::string>::_getter},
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
  for (uint32_t i = 0U; i < ir_attr_names.size(); i++) {
    auto setter = attr_setters.find(ir_attr_types[i]);
    if (setter == attr_setters.end()) {
      throw std::runtime_error(ir_attr_names[i] + " type \"" + ir_attr_types[i] + "\" is not supported.");
    }

    auto getter = attr_getters.find(ir_attr_types[i]);
    if (getter == attr_getters.end()) {
      throw std::runtime_error(ir_attr_names[i] + " type \"" + ir_attr_types[i] + "\" is not supported.");
    }

    getsetters.push_back({ir_attr_names[i].c_str(), getter->second, setter->second, "", PyLong_FromLong(i)});
  }

  methods.push_back({nullptr});
  members.push_back({nullptr});
  getsetters.push_back({nullptr});

  this->pytype = {PyVarObject_HEAD_INIT(nullptr, 0)};
  pytype.tp_name = op_type.c_str();
  pytype.tp_doc = op_type.c_str();
  pytype.tp_base = &Operator::Type;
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
  if (!PyArg_ParseTuple(args, "O!", &pyascir::HintGraph::Type, &graph_object)) {
    return PyErr_Format(PyExc_TypeError, "Argument must be a HintGraph object");
  }

  auto graph = (pyascir::HintGraph::Object *)graph_object;
  auto debug_str = ascir::utils::DebugStr(*graph->graph);
  return PyUnicode_FromString(debug_str.c_str());
}

static PyObject *UtilsDumpGraph(PyObject *self_pyobject, PyObject *args) {
  Py_RETURN_NONE;
}

static bool ComputeGraphDeserialize(const std::string to_be_deserialized, PyObject* py_obj) {
  // construct HintComputeGraph instance
  if (pyascir::HintComputeGraph::_init(py_obj, nullptr, nullptr) < 0) {
    Py_DECREF(py_obj);
    GELOGE(ge::FAILED, "ComputeGraphDeserialize HintComputeGraph init fail");
    PyErr_SetString(PyExc_RuntimeError, "HintComputeGraph init fail");
    return false;
  }
  auto compute_graph = (pyascir::HintComputeGraph::Object *)py_obj;
  ge::ModelSerializeImp serialize_imp;
  ge::proto::GraphDef graph_def;
  GE_CHK_BOOL_RET_STATUS(google::protobuf::TextFormat::ParseFromString(to_be_deserialized, &graph_def),
                         ge::FAILED, "ComputeGraph ParseFromString fail");
  GE_CHK_BOOL_RET_STATUS(serialize_imp.UnserializeGraph(compute_graph->compute_graph, graph_def),
                         ge::FAILED, "ModelSerializeImp deserialize ComputeGraph fail");
  GELOGI("ComputeGraphDeserialize finish");
  return true;
}

static PyObject *UtilsDeserialize(PyObject *self_pyobject, PyObject *args, PyObject *kwds)
{
  std::string type_graph = "asc_graph";
  std::string type_shape_info = "symbol_source_info";
  std::string type_compute_graph = "compute_graph";
  const char* type = nullptr;
  const char* obj = nullptr;
  std::string type_str;
  std::string obj_str;

  if (!PyArg_ParseTuple(args, "ss", &type, &obj)) {
    return PyErr_Format(PyExc_TypeError, "UtilsDeserialize param parse failed");
  }

  type_str = std::string(type);
  obj_str = std::string(obj);
  GELOGI("UtilsDeserialize type: %s, obj: %s", type_str.c_str(), obj_str.c_str());
  if (type_str == type_graph) {
    PyObject* hint_graph_obj = pyascir::HintGraph::_new(&pyascir::HintGraph::Type, nullptr, nullptr);
    if (hint_graph_obj == nullptr) {
      return PyErr_Format(PyExc_TypeError, "HintGraph new fail");
    }
    // construct HinGraph instance
    PyObject* name_obj = PyUnicode_FromString("");
    PyObject* args = PyTuple_Pack(1, name_obj);
    if (pyascir::HintGraph::_init(hint_graph_obj, args, nullptr) < 0) {
      Py_DECREF(hint_graph_obj);
      Py_DECREF(args);
      return PyErr_Format(PyExc_TypeError, "HintGraph init fail");
    }
    Py_DECREF(args);
    auto hint_graph = (pyascir::HintGraph::Object *)hint_graph_obj;
    ge::AscGraph tmp_graph("fused_graph");
    auto ret = ge::AscGraphUtils::DeserializeFromReadable(obj_str, tmp_graph);
    if (ret != 0) {
      return PyErr_Format(PyExc_TypeError, "HintGraph DeserializeFromReadable fail");
    }
    hint_graph->graph->CopyFrom(tmp_graph);
    return (PyObject *)hint_graph;
  } else if (type_str == type_shape_info) {
    pyascir::ShapeInfo::Object *shape_info = nullptr;
    // todo deserialize obj to shape_info
    return (PyObject *)shape_info;
  } else if (type_str == type_compute_graph) {
    PyObject* hint_compute_graph_obj = pyascir::HintComputeGraph::_new(&pyascir::HintComputeGraph::Type, nullptr, nullptr);
    if (hint_compute_graph_obj == nullptr) {
      return PyErr_Format(PyExc_TypeError, "HintComputeGraph new fail");
    }
    if (!ComputeGraphDeserialize(obj_str, hint_compute_graph_obj)) {
      GELOGE(ge::FAILED, "HintComputeGraph Deserialize fail");
      return PyErr_Format(PyExc_TypeError, "HintComputeGraph Deserialize fail");
    }
    return hint_compute_graph_obj;
  }

  return PyErr_Format(PyExc_TypeError, "value of type is invalid");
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
      std::pair{"SizeExpr", &pyascir::SizeExpr::Type},
      std::pair{"Axis", &pyascir::Axis::Type},
      std::pair{"OperatorOutput", &pyascir::OpsOperatorOutput::Type},
      std::pair{"AscNodeAttr", &pyascir::AscNodeAttr::Type},
      std::pair{"ApiInfo", &pyascir::ApiInfo::Type},
      std::pair{"SchedInfo", &pyascir::SchedInfo::Type},
      std::pair{"Operator", &pyascir::Operator::Type},
      std::pair{"HintGraph", &pyascir::HintGraph::Type},
      std::pair{"HintComputeGraph", &pyascir::HintComputeGraph::Type},
      std::pair{"ShapeInfo", &pyascir::ShapeInfo::Type},
      std::pair{"ScheduleResult", &pyascir::ScheduleResult::Type},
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
  // ApiInfo::Type
  ApiInfo::Type.tp_name = "ApiInfo";
  ApiInfo::Type.tp_basicsize = sizeof(ApiInfo::Object);
  ApiInfo::Type.tp_itemsize = 0;
  ApiInfo::Type.tp_dealloc = ApiInfo::_dealloc;
  ApiInfo::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ApiInfo::Type.tp_doc = "Api compute type attrs.";
  ApiInfo::Type.tp_methods = nullptr;
  ApiInfo::Type.tp_members = nullptr;
  ApiInfo::Type.tp_getset = ApiInfo::GetSetters;
  ApiInfo::Type.tp_init = nullptr;
  ApiInfo::Type.tp_new = nullptr;
  // SchedInfo::Type
  SchedInfo::Type.tp_name = "SchedInfo";
  SchedInfo::Type.tp_basicsize = sizeof(SchedInfo::Object);
  SchedInfo::Type.tp_itemsize = 0;
  SchedInfo::Type.tp_dealloc = SchedInfo::_dealloc;
  SchedInfo::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  SchedInfo::Type.tp_doc = "Scheduled info attrs.";
  SchedInfo::Type.tp_methods = nullptr;
  SchedInfo::Type.tp_members = nullptr;
  SchedInfo::Type.tp_getset = SchedInfo::GetSetters;
  SchedInfo::Type.tp_init = nullptr;
  SchedInfo::Type.tp_new = nullptr;
  // AscNodeAttr::Type
  AscNodeAttr::Type.tp_name = "AscNodeAttr";
  AscNodeAttr::Type.tp_basicsize = sizeof(AscNodeAttr::Object);
  AscNodeAttr::Type.tp_itemsize = 0;
  AscNodeAttr::Type.tp_dealloc = AscNodeAttr::_dealloc;
  AscNodeAttr::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  AscNodeAttr::Type.tp_doc = "Node attributes.";
  AscNodeAttr::Type.tp_methods = nullptr;
  AscNodeAttr::Type.tp_members = AscNodeAttr::Members;
  AscNodeAttr::Type.tp_init = nullptr;
  AscNodeAttr::Type.tp_new = nullptr;
  // OpsOperatorOutput::Type
  OpsOperatorOutput::Type.tp_name = "OpsOperatorOutput";
  OpsOperatorOutput::Type.tp_basicsize = sizeof(OpsOperatorOutput::Object);
  OpsOperatorOutput::Type.tp_itemsize = 0;
  OpsOperatorOutput::Type.tp_dealloc = OpsOperatorOutput::_dealloc;
  OpsOperatorOutput::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  OpsOperatorOutput::Type.tp_getset = OpsOperatorOutput::GetSetters;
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

  PyModule_AddObject(dtypes_module, "float32", PyLong_FromLong(ge::DT_FLOAT));
  PyModule_AddObject(dtypes_module, "float16", PyLong_FromLong(ge::DT_FLOAT16));
  PyModule_AddObject(dtypes_module, "int64", PyLong_FromLong(ge::DT_INT64));
  PyModule_AddObject(dtypes_module, "int8", PyLong_FromLong(ge::DT_INT8));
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
