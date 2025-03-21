#include "pyascir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascgen_log.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "pyascir_types.h"

/** SizeExpr */
namespace pyascir {
PyNumberMethods SizeExpr::NumberMethods;
PyMemberDef SizeExpr::Members[] = {
    {"expression", T_OBJECT, offsetof(SizeExpr::Object, expression), 0, "Pointer of ge::Expression"}, {NULL}};

PyTypeObject SizeExpr::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};

void SizeExpr::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  delete self_->expression;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *SizeExpr::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  self->expression = nullptr;
  return (PyObject *)self;
}

int SizeExpr::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  PyObject *num = nullptr;
  if (!PyArg_ParseTuple(args, "|O", &num)) {
    return -1;
  }

  auto self = (Object *)self_pyobject;
  // asc.SizeExpr() = 1
  if (num == nullptr) {
    auto symbol = new ge::Symbol(1);
    if (symbol == nullptr) {
      return -1;
    }
    self->expression = symbol;
    return 0;
  }

  // ascir.SizeExpr(const_var)
  if (PyLong_Check(num)) {
    auto symbol = new(std::nothrow) ge::Symbol(PyLong_AsLong(num));
    if (symbol == nullptr) {
      return -1;
    }
    self->expression = symbol;
    return 0;
  } else if (PyObject_IsInstance(num, (PyObject *)&SizeExpr::Type)) {
    auto size = (SizeExpr::Object *)num;
    self->expression = new (std::nothrow) ge::Expression(*size->expression);
  }
  return -1;
}

int SizeExpr::_init(PyObject *self_pyobject, const ge::Expression &expr) {
  auto self = (Object *)self_pyobject;
  auto expression = new(std::nothrow) ge::Expression(expr);
  if (expression == nullptr) {
    return -1;
  }
  self->expression = expression;
  return 0;
}

PyObject *SizeExpr::FromSizeExpr(const ge::Expression &expr) {
  auto size = _new(&SizeExpr::Type, nullptr, nullptr);
  if (size == nullptr) {
    return nullptr;
  }
  _init(size, expr);
  Py_IncRef(size);
  return size;
}

const ge::Expression SizeExpr::AsSizeExpr(PyObject *obj) {
  if (PyLong_Check(obj)) {
    return ge::Symbol(PyLong_AsLong(obj));
  } else if (PyObject_IsInstance(obj, (PyObject *)&SizeExpr::Type)) {
    ge::Expression size_expr;
    auto size = (SizeExpr::Object *)obj;
    return ge::Expression(*size->expression);
  }
  return ge::Expression();
}

PyObject *SizeExpr::_add(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left + right);
}

PyObject *SizeExpr::_div(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left / right);
}

PyObject *SizeExpr::_mul(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left * right);
}

PyObject *SizeExpr::_pow(PyObject *self, PyObject *args, PyObject *modulo) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(ge::sym::Pow(left, right));
}

PyObject *SizeExpr::_compare(PyObject *self, PyObject *other, int op) {
  if (op == Py_EQ) {
    ge::Expression left = SizeExpr::AsSizeExpr(self);
    ge::Expression right = SizeExpr::AsSizeExpr(other);
    if (left == right) {
      return Py_True;
    }
    return Py_False;
  } else {
    return nullptr;
  }
}
}  // namespace pyascir

/** Axis */
namespace pyascir {
PyMemberDef Axis::Members[] = {{"id", T_INT, offsetof(Axis::Object, id), 0, "Axis id"},
                               {"size", T_OBJECT, offsetof(Axis::Object, size), 0, "Size expression"},
                               {"name", T_OBJECT, offsetof(Axis::Object, name), 0, "Name"},
                               {"type", T_OBJECT, offsetof(Axis::Object, type), 0, "Type"},
                               {NULL}};

PyTypeObject Axis::Type = {PyVarObject_HEAD_INIT(NULL, 0)};

void Axis::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->size);
  Py_XDECREF(self_->name);
  Py_XDECREF(self_->type);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *Axis::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->id = -1;
    self->size = Py_None;
    self->name = Py_None;
    self->type = Py_None;
  }
  return (PyObject *)self;
}

int Axis::_init(PyObject *self_pyobject, int id, const ge::Expression &size, const char *name, ge::Axis::Type type) {
  auto size_object = SizeExpr::_new(&SizeExpr::Type, nullptr, nullptr);
  if (size_object == nullptr) {
    return -1;
  }

  SizeExpr::_init(size_object, size);
  Py_IncRef(size_object);

  auto self = (Object *)self_pyobject;
  self->id = id;
  self->size = size_object;
  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(std::to_string(static_cast<uint32_t>(type)).c_str());
  return 0;
}
}  // namespace pyascir

/** Operator */
namespace pyascir {
PyMemberDef Operator::Members[] = {{"name", T_OBJECT_EX, offsetof(Operator::Object, name)},
                                   {"type", T_OBJECT_EX, offsetof(Operator::Object, type)},
                                   {nullptr}};

PyMethodDef Operator::Methods[] = {{nullptr}};

PyTypeObject Operator::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

void Operator::_dealloc(PyObject *self_pyobject) {
  auto self = (Object *)self_pyobject;

  Py_XDECREF(self->name);
  Py_XDECREF(self->type);

  if (self->op != nullptr) {
    // May the derived operator class will change and delete the op
    delete self->op;
  }

  Py_TYPE(self)->tp_free(self_pyobject);
}

PyObject *Operator::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->type = nullptr;
  self->op = nullptr;

  return (PyObject *)self;
}

int Operator::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)self_pyobject;

  char *name;
  char *type;
  if (!PyArg_ParseTuple(args, "ss", &name, &type)) {
    return -1;
  }

  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(type);
  self->op = new ge::Operator(name, type);

  return 0;
}
}  // namespace pyascir

/** HintGraph */
namespace pyascir {
void HintGraph::_dealloc(PyObject *self_pyobject) {
  auto self = (Object *)self_pyobject;

  Py_XDECREF(self->name);
  Py_XDECREF(self);

  delete self->graph;

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *HintGraph::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->graph = nullptr;

  return (PyObject *)self;
}

int HintGraph::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)self_pyobject;

  self->name = PyUnicode_FromString("fused_graph");
  self->graph = new ge::AscGraph("fused_graph");
  return 0;
}

PyObject *HintGraph::_create_size(PyObject *self_pyobject, PyObject *args) {
  char *size_var_name = nullptr;
  if (!PyArg_ParseTuple(args, "s", &size_var_name)) {
    return nullptr;
  }

  auto self = (Object *)self_pyobject;
  auto expression = self->graph->CreateSizeVar(size_var_name);
  if (!expression.IsValid()) {
    return nullptr;
  }

  auto new_size_pyobject = SizeExpr::_new(&SizeExpr::Type, nullptr, nullptr);
  if (new_size_pyobject == nullptr) {
    return nullptr;
  }
  SizeExpr::_init(new_size_pyobject, expression);

  Py_INCREF(new_size_pyobject);
  return new_size_pyobject;
}

PyObject *HintGraph::_create_axis(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  char *name;
  PyObject *size;
  if (!PyArg_ParseTuple(args, "sO", &name, &size)) {
    PyErr_SetString(PyExc_TypeError, "Input type is invalid.");
    return nullptr;
  }
  auto tmp = SizeExpr::AsSizeExpr(size);

  auto self = (Object *)self_pyobject;
  auto new_axis = self->graph->CreateAxis(name, SizeExpr::AsSizeExpr(size));
  auto axis_object = Axis::_new(&Axis::Type, nullptr, nullptr);
  if (axis_object == nullptr) {
    return nullptr;
  }
  Axis::_init(axis_object, new_axis.id, new_axis.size, new_axis.name.c_str(), new_axis.type);
  Py_INCREF(axis_object);
  return axis_object;
}

ge::Expression GetAxisSize(const std::vector<ge::AxisPtr> &all_axes, ge::AxisId id) {
  for (auto &ax : all_axes) {
    if (ax->id == id) {
      return ax->size;
    }
  }
  return ge::Symbol(0);
}
// To be optimized.
void UpdateEquivalentAxes(const std::map<ge::AxisId, vector<ge::AxisId>> &axis_map, ge::AscGraph &asc_graph) {
  auto all_axis = asc_graph.GetAllAxis();
  for (auto node : asc_graph.GetAllNodes()) {
    auto sched_axis = node->attr.sched.axis;
    vector<ge::AxisId> updated_axis;
    for (auto axis : sched_axis) {
      if (axis_map.find(axis) != axis_map.end()) {
        for (auto it : axis_map.at(axis)) {
          updated_axis.emplace_back(it);
        }
      } else {
        updated_axis.emplace_back(axis);
      }
    }
    node->attr.sched.axis = updated_axis;

    for (auto output : node->outputs()) {
      auto tensor_axis = output->attr.axis;
      auto strides = output->attr.strides;
      auto repeats = output->attr.repeats;

      vector<ge::AxisId> updated_tensor_axis;
      vector<ge::Expression> updated_strides;
      vector<ge::Expression> updated_repeats;
      for (int i = 0; i < tensor_axis.size(); i++) {
        auto axis = tensor_axis[i];
        auto stride = strides[i];
        auto repeat = repeats[i];

        if (axis_map.find(axis) != axis_map.end()) {
          if (axis_map.at(axis).size() == 1) {
            updated_repeats.emplace_back(repeat);
          }
          for (int j = 0; j < axis_map.at(axis).size(); j++) {
            auto map_axis_id = axis_map.at(axis)[j];
            updated_tensor_axis.emplace_back(map_axis_id);
            if (axis_map.at(axis).size() > 1) {
              updated_repeats.emplace_back(GetAxisSize(all_axis, map_axis_id));
            }

            auto new_stride = stride;
            for (int n = j + 1; n < axis_map.at(axis).size(); n++) {
              auto axis_id = axis_map.at(axis)[n];
              new_stride = new_stride * GetAxisSize(all_axis, axis_id);
            }

            updated_strides.emplace_back(new_stride);
          }
        } else {
          updated_tensor_axis.emplace_back(axis);
          updated_strides.emplace_back(stride);
          updated_repeats.emplace_back(repeat);
        }
      }
      output->attr.axis = updated_tensor_axis;
      output->attr.strides = updated_strides;
      output->attr.repeats = updated_repeats;
    }
  }
}

PyObject *HintGraph::_set_axis_map(PyObject *self_pyobject, PyObject *args) {
  PyObject *axis_map_py;
  if (!PyArg_ParseTuple(args, "O", &axis_map_py)) {
    return nullptr;
  }
  std::map<ge::AxisId, vector<ge::AxisId>> axis_map;
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  while (PyDict_Next(axis_map_py, &pos, &key, &value)) {
    if (PyObject_IsInstance(key, (PyObject *)&Axis::Type)) {
      auto key_axis = (Axis::Object *)key;
      for (int i = 0; i < PyList_Size(value); i++) {
        auto val = PyList_GetItem(value, i);
        auto val_axis = (Axis::Object *)val;
        axis_map[key_axis->id].push_back(val_axis->id);
      }
    } else {
      PyErr_SetString(PyExc_TypeError, "Input type is invalid.");
      return nullptr;
    }
  }
  auto self = (Object *)self_pyobject;
  if (self->graph == nullptr) {
    return nullptr;
  }
  UpdateEquivalentAxes(axis_map, *self->graph);
  Py_RETURN_NONE;
}

PyObject *HintGraph::FromGraph(ge::AscGraph *graph) {
  auto graph_object = (HintGraph::Object *)HintGraph::_new(&HintGraph::Type, nullptr, nullptr);
  if (graph_object == nullptr) {
    return nullptr;
  }

  graph_object->name = PyUnicode_FromString(graph->GetName().c_str());
  graph_object->graph = new ge::AscGraph(graph->GetName().c_str());
  if (graph_object->graph == nullptr) {
    return nullptr;
  }

  graph_object->graph->CopyFrom(*graph);
  Py_INCREF(graph_object);
  return (PyObject *)graph_object;
}

PyObject *HintGraph::get_input_num(PyObject *self_pyobject) {
  auto self = (HintGraph::Object *)self_pyobject;
  int64_t input_num = 0;
  if (self->graph == nullptr) {
    PyErr_SetString(PyExc_TypeError, "graph is nullptr.");
    return PyLong_FromLong(-1);
  }
  for (auto input : self->graph->GetInputNodes()) {
    if (!ge::ops::IsOps<ge::ascir_op::Data>(input)) {
      PyErr_SetString(PyExc_TypeError, "Input type is invalid.");
      return PyLong_FromLong(-1);
    }
    input_num++;
  }
  return PyLong_FromLong(input_num);
}

PyObject *HintGraph::get_output_num(PyObject *self_pyobject) {
  auto self = (HintGraph::Object *)self_pyobject;
  int64_t output_num = 0;
  if (self->graph == nullptr) {
    PyErr_SetString(PyExc_TypeError, "graph is nullptr.");
    return PyLong_FromLong(-1);
  }
  for (auto output : self->graph->GetAllNodes()) {
    if (ge::ops::IsOps<ge::ascir_op::Output>(output)) {
      output_num++;
    }
  }
  return PyLong_FromLong(output_num);
}

PyObject *HintGraph::get_name(PyObject *self_pyobject) {
  auto self = (HintGraph::Object *)self_pyobject;
  if (self->graph == nullptr) {
    PyErr_SetString(PyExc_TypeError, "graph is nullptr.");
    return PyUnicode_FromString("");
  }
  return PyUnicode_FromString(self->graph->GetName().c_str());
}

PyObject *HintGraph::set_name(PyObject *self_pyobject, PyObject *args) {
  auto self = (HintGraph::Object *)self_pyobject;
  char *graph_name = nullptr;
  if (!PyArg_ParseTuple(args, "s", &graph_name)) {
    PyErr_SetString(PyExc_TypeError, "name is invalid.");
    return nullptr;
  }

  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(*(self->graph));
  GE_ASSERT_NOTNULL(compute_graph);
  compute_graph->SetName(std::string(graph_name));

  Py_RETURN_NONE;
}

PyMemberDef HintGraph::Members[] = {{"name", T_OBJECT_EX, offsetof(HintGraph::Object, name), 0, NULL}, {NULL}};

PyMethodDef HintGraph::Methods[] = {
    {"create_size", (PyCFunction)HintGraph::_create_size, METH_VARARGS, "Create a size variable"},
    {"create_axis", (PyCFunction)HintGraph::_create_axis, METH_VARARGS | METH_KEYWORDS, "Create an axis"},
    {"set_axis_map", (PyCFunction)HintGraph::_set_axis_map, METH_VARARGS, "Set graph axismap"},
    {"get_input_num", (PyCFunction)HintGraph::get_input_num, METH_NOARGS, "Get graph input num"},
    {"get_output_num", (PyCFunction)HintGraph::get_output_num, METH_NOARGS, "Get graph output num"},
    {"get_name", (PyCFunction)HintGraph::get_name, METH_NOARGS, "Get graph name"},
    {"set_name", (PyCFunction)HintGraph::set_name, METH_VARARGS, "Set graph name"},
    {NULL}};

PyTypeObject HintGraph::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** HintComputeGraph */
namespace pyascir {
void HintComputeGraph::_dealloc(PyObject *self_pyobject) {
  auto self = (Object *)self_pyobject;
  Py_XDECREF(self);
  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *HintComputeGraph::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self == nullptr) {
    GELOGE(ge::FAILED, "HintComputeGraph alloc fail");
    return nullptr;
  }

  self->compute_graph = nullptr;
  return (PyObject *)self;
}

int HintComputeGraph::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)self_pyobject;
  self->compute_graph = std::make_shared<ge::ComputeGraph>("fused_graph");
  return 0;
}

PyObject *HintComputeGraph::get_info(PyObject *self_pyobject) {
  auto self = (HintComputeGraph::Object *)self_pyobject;
  if (self->compute_graph == nullptr) {
    GELOGW("HintComputeGraph is null");
    return PyUnicode_FromString("");
  }
  std::stringstream ss;
  ss << self->compute_graph->GetName() << std::endl;
  ss << "Node num:" << self->compute_graph->GetDirectNodesSize() << std::endl;
  for (auto &node : self->compute_graph->GetDirectNodePtr()) {
    ss << "Node name: " << node->GetName() << ", Node type: " << node->GetType() << std::endl;
  }
  return PyUnicode_FromString(ss.str().c_str());
}

PyMemberDef HintComputeGraph::Members[] = {{nullptr}};
PyMethodDef HintComputeGraph::Methods[] = {
  {"get_info", (PyCFunction)HintComputeGraph::get_info, METH_NOARGS, "Get compute graph info"},
  {nullptr}};

PyTypeObject HintComputeGraph::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** ShapeInfo */
namespace pyascir {
void ShapeInfo::_dealloc(PyObject *self_pyobject) {
  auto self = (ShapeInfo::Object*)self_pyobject;

  self->shape_info.clear();

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *ShapeInfo::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  ShapeInfo::Object* self = (ShapeInfo::Object*)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->shape_info = std::map<std::string, std::string>();
  }
  return (PyObject*)self;
}

int ShapeInfo::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  auto self = (ShapeInfo::Object *)self_pyobject;
  PyObject* dict = nullptr;
  if (!PyArg_ParseTuple(args, "|O!", &PyDict_Type, &dict)) {
    return -1;
  }

  if (dict) {
    PyObject* key, *value;
    Py_ssize_t pos = 0;

    while (PyDict_Next(dict, &pos, &key, &value)) {
      if (!PyUnicode_Check(key) || !PyUnicode_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "Dictionary keys and values must be strings");
        return -1;
      }

      std::string key_str = PyUnicode_AsUTF8(key);
      std::string value_str = PyUnicode_AsUTF8(value);
      self->shape_info[key_str] = value_str;
    }
  }
  return 0;
}

PyMemberDef ShapeInfo::Members[] = {{nullptr}};
PyMethodDef ShapeInfo::Methods[] = {{nullptr}};

PyTypeObject ShapeInfo::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** ScheduleResult */
namespace pyascir {
void ScheduleResult::_dealloc(PyObject *self_pyobject) {
  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *ScheduleResult::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  return (PyObject *)self;
}

int32_t ScheduleResult::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  return 0;
}

PyMemberDef ScheduleResult::Members[] = {{nullptr}};

PyGetSetDef ScheduleResult::GetSetters[] = {
    {"schedule_groups", (getter)ScheduleResult::_get_schedule_groups, nullptr, "schedule groups"},
    {nullptr} /* Sentinel */
};

PyMethodDef ScheduleResult::Methods[] = {
    {"add_schedule_group", (PyCFunction)ScheduleResult::_add_schedule_group, METH_VARARGS | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject ScheduleResult::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

PyObject *ScheduleResult::FromScheduleResult(ascir::ScheduleResult &schedule_result) {
  auto object = (ScheduleResult::Object *)ScheduleResult::_new(&ScheduleResult::Type, nullptr, nullptr);
  if (object == nullptr) {
    return nullptr;
  }

  object->schedule_result = std::move(schedule_result);
  Py_INCREF(object);
  return (PyObject *)object;
}

PyObject *ScheduleResult::_add_schedule_group(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  PyObject *list_impl_graphs = nullptr;
  if (!PyArg_ParseTuple(args, "O", &list_impl_graphs)) {
    return PyErr_Format(PyExc_TypeError, "Expect one arg: a list of impl graphs.");
  }
  std::vector<ge::AscGraph> impl_graphs;
  for (Py_ssize_t i = 0; i < PyList_Size(list_impl_graphs); i++) {
    auto graph = (pyascir::HintGraph::Object *) PyList_GetItem(list_impl_graphs, i);
    if (!PyObject_IsInstance((PyObject *) graph, (PyObject *) &pyascir::HintGraph::Type)) {
      return PyErr_Format(PyExc_TypeError, "requires a list of impl graphs.");
    }
    auto &impl_graph = impl_graphs.emplace_back(graph->graph->GetName().c_str());
    impl_graph.CopyFrom(*graph->graph);
  }
  auto self = reinterpret_cast<ScheduleResult::Object *>(self_pyobject);
  self->schedule_result.schedule_groups.emplace_back(ascir::ScheduleGroup{impl_graphs});
  Py_RETURN_NONE;
}

PyObject *ScheduleResult::_get_schedule_groups(PyObject *self_pyobject) {
  std::vector<ge::AscGraph> impl_graphs;
  PyObject *list_schedule_group = PyList_New(0);
  auto self = reinterpret_cast<ScheduleResult::Object *>(self_pyobject);
  for (auto &schedule_group : self->schedule_result.schedule_groups) {
    PyObject *list_impl_graphs = PyList_New(0);
    for (auto &impl_graph : schedule_group.impl_graphs) {
      PyList_Append(list_impl_graphs, pyascir::HintGraph::FromGraph(&impl_graph));
    }
    PyList_Append(list_schedule_group, list_impl_graphs);
  }
  return list_schedule_group;
}
}  // namespace pyascir

void pyascir_types_type_init() {
  using namespace pyascir;
  // SizeExpr::NumberMethods
  SizeExpr::NumberMethods.nb_add = SizeExpr::_add;
  SizeExpr::NumberMethods.nb_multiply = SizeExpr::_mul;
  SizeExpr::NumberMethods.nb_power = SizeExpr::_pow;
  SizeExpr::NumberMethods.nb_true_divide = SizeExpr::_div;
  // SizeExpr::Type
  SizeExpr::Type.tp_name = "SizeExpr";
  SizeExpr::Type.tp_basicsize = sizeof(SizeExpr::Object);
  SizeExpr::Type.tp_itemsize = 0;
  SizeExpr::Type.tp_dealloc = SizeExpr::_dealloc;
  SizeExpr::Type.tp_as_number = &SizeExpr::NumberMethods;
  SizeExpr::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  SizeExpr::Type.tp_doc = "SizeExpr object";
  SizeExpr::Type.tp_richcompare = SizeExpr::_compare;
  SizeExpr::Type.tp_methods = nullptr;
  SizeExpr::Type.tp_members = SizeExpr::Members;
  SizeExpr::Type.tp_init = SizeExpr::_init;
  SizeExpr::Type.tp_new = SizeExpr::_new;
  // Axis::Type
  Axis::Type.tp_name = "Axis";
  Axis::Type.tp_basicsize = sizeof(Axis::Object);
  Axis::Type.tp_itemsize = 0;
  Axis::Type.tp_dealloc = Axis::_dealloc;
  Axis::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Axis::Type.tp_doc = "Axis object";
  Axis::Type.tp_methods = nullptr;
  Axis::Type.tp_members = Axis::Members;
  Axis::Type.tp_init = nullptr;
  Axis::Type.tp_new = Axis::_new;
  // Operator::Type
  Operator::Type.tp_name = "Operator";
  Operator::Type.tp_basicsize = sizeof(Operator::Object);
  Operator::Type.tp_itemsize = 0;
  Operator::Type.tp_dealloc = Operator::_dealloc;
  Operator::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Operator::Type.tp_doc = "Operator.";
  Operator::Type.tp_methods = Operator::Methods;
  Operator::Type.tp_members = Operator::Members;
  Operator::Type.tp_init = Operator::_init;
  Operator::Type.tp_new = Operator::_new;
  // HintGraph::Type
  HintGraph::Type.tp_name = "HintGraph";
  HintGraph::Type.tp_basicsize = sizeof(HintGraph::Object);
  HintGraph::Type.tp_itemsize = 0;
  HintGraph::Type.tp_dealloc = HintGraph::_dealloc;
  HintGraph::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  HintGraph::Type.tp_doc = "HintGraph object";
  HintGraph::Type.tp_methods = HintGraph::Methods;
  HintGraph::Type.tp_members = HintGraph::Members;
  HintGraph::Type.tp_init = HintGraph::_init;
  HintGraph::Type.tp_new = HintGraph::_new;
  // HintComputeGraph::Type
  HintComputeGraph::Type.tp_name = "HintComputeGraph";
  HintComputeGraph::Type.tp_basicsize = sizeof(HintComputeGraph::Object);
  HintComputeGraph::Type.tp_itemsize = 0;
  HintComputeGraph::Type.tp_dealloc = HintComputeGraph::_dealloc;
  HintComputeGraph::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  HintComputeGraph::Type.tp_doc = "HintComputeGraph object";
  HintComputeGraph::Type.tp_methods = HintComputeGraph::Methods;
  HintComputeGraph::Type.tp_members = HintComputeGraph::Members;
  HintComputeGraph::Type.tp_init = HintComputeGraph::_init;
  HintComputeGraph::Type.tp_new = HintComputeGraph::_new;
  // ShapeInfo::Type
  ShapeInfo::Type.tp_name = "ShapeInfo";
  ShapeInfo::Type.tp_basicsize = sizeof(ShapeInfo::Object);
  ShapeInfo::Type.tp_itemsize = 0;
  ShapeInfo::Type.tp_dealloc = ShapeInfo::_dealloc;
  ShapeInfo::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ShapeInfo::Type.tp_doc = "ShapeInfo object";
  ShapeInfo::Type.tp_methods = ShapeInfo::Methods;
  ShapeInfo::Type.tp_members = ShapeInfo::Members;
  ShapeInfo::Type.tp_init = ShapeInfo::_init;
  ShapeInfo::Type.tp_new = ShapeInfo::_new;
  // ScheduleResult::Type
  ScheduleResult::Type.tp_name = "ScheduleResult";
  ScheduleResult::Type.tp_basicsize = sizeof(ScheduleResult::Object);
  ScheduleResult::Type.tp_itemsize = 0;
  ScheduleResult::Type.tp_dealloc = ScheduleResult::_dealloc;
  ScheduleResult::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ScheduleResult::Type.tp_doc = "ScheduleResult object";
  ScheduleResult::Type.tp_methods = ScheduleResult::Methods;
  ScheduleResult::Type.tp_members = ScheduleResult::Members;
  ScheduleResult::Type.tp_getset = ScheduleResult::GetSetters;
  ScheduleResult::Type.tp_init = ScheduleResult::_init;
  ScheduleResult::Type.tp_new = ScheduleResult::_new;
}
