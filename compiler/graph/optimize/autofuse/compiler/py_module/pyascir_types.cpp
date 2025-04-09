#include "pyascir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascgen_log.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "pyascir_types.h"

/** SizeExpr */
namespace pyascir {
PyNumberMethods SizeExpr::NumberMethods;
PyMemberDef SizeExpr::members[] = {
    {"expression", T_OBJECT, offsetof(SizeExpr::Object, expression), 0, "Pointer of ge::Expression"}, {NULL}};

PyTypeObject SizeExpr::type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};

void SizeExpr::Dealloc(PyObject *self) {
  auto self_ = reinterpret_cast<SizeExpr::Object *>(self);
  delete self_->expression;
  Py_TYPE(self)->tp_free(reinterpret_cast<SizeExpr::Object *>(self));
}

PyObject *SizeExpr::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<SizeExpr::Object *>(type->tp_alloc(type, 0));
  self->expression = nullptr;
  return reinterpret_cast<PyObject *>(self);
}

int SizeExpr::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)kwargs;
  PyObject *num = nullptr;
  if (!PyArg_ParseTuple(args, "|O", &num)) {
    return -1;
  }

  auto self = reinterpret_cast<SizeExpr::Object *>(self_pyobject);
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
  } else if (PyObject_IsInstance(num, reinterpret_cast<PyObject *>(&SizeExpr::type)) == kPythonSuccess) {
    auto size = (SizeExpr::Object *)num;
    self->expression = new (std::nothrow) ge::Expression(*size->expression);
  }
  return -1;
}

int SizeExpr::Init(PyObject *self_pyobject, const ge::Expression &expr) {
  auto self = reinterpret_cast<SizeExpr::Object *>(self_pyobject);
  auto expression = new(std::nothrow) ge::Expression(expr);
  if (expression == nullptr) {
    return -1;
  }
  self->expression = expression;
  return 0;
}

PyObject *SizeExpr::FromSizeExpr(const ge::Expression &expr) {
  auto size = New(&SizeExpr::type, nullptr, nullptr);
  if (size == nullptr) {
    return nullptr;
  }
  Init(size, expr);
  Py_IncRef(size);
  return size;
}

const ge::Expression SizeExpr::AsSizeExpr(PyObject *obj) {
  if (PyLong_Check(obj)) {
    return ge::Symbol(PyLong_AsLong(obj));
  } else if (PyObject_IsInstance(obj, reinterpret_cast<PyObject *>(&SizeExpr::type)) == kPythonSuccess) {
    ge::Expression size_expr;
    auto size = (SizeExpr::Object *)obj;
    return ge::Expression(*size->expression);
  }
  return ge::Expression();
}

PyObject *SizeExpr::Add(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left + right);
}

PyObject *SizeExpr::Div(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left / right);
}

PyObject *SizeExpr::Mul(PyObject *self, PyObject *args) {
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(left * right);
}

PyObject *SizeExpr::Pow(PyObject *self, PyObject *args, PyObject *modulo) {
  (void)modulo;
  ge::Expression left = SizeExpr::AsSizeExpr(self);
  ge::Expression right = SizeExpr::AsSizeExpr(args);
  if (!left.IsValid() || !right.IsValid()) {
    return nullptr;
  }
  return FromSizeExpr(ge::sym::Pow(left, right));
}

PyObject *SizeExpr::Compare(PyObject *self, PyObject *other, int op) {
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
PyMemberDef Axis::members[] = {{"id", T_INT, offsetof(Axis::Object, id), 0, "Axis id"},
                               {"size", T_OBJECT, offsetof(Axis::Object, size), 0, "Size expression"},
                               {"name", T_OBJECT, offsetof(Axis::Object, name), 0, "Name"},
                               {"type", T_OBJECT, offsetof(Axis::Object, type), 0, "Type"},
                               {NULL}};

PyTypeObject Axis::type = {PyVarObject_HEAD_INIT(NULL, 0)};

void Axis::Dealloc(PyObject *self) {
  auto self_ = reinterpret_cast<Axis::Object *>(self);
  Py_XDECREF(self_->size);
  Py_XDECREF(self_->name);
  Py_XDECREF(self_->type);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *Axis::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<Axis::Object *>(type->tp_alloc(type, 0));
  if (self != nullptr) {
    self->id = -1;
    self->size = Py_None;
    self->name = Py_None;
    self->type = Py_None;
  }
  return reinterpret_cast<PyObject *>(self);
}

int Axis::Init(PyObject *self_pyobject, int id, const ge::Expression &size, const char *name, ge::Axis::Type type) {
  auto size_object = SizeExpr::New(&SizeExpr::type, nullptr, nullptr);
  if (size_object == nullptr) {
    return -1;
  }

  SizeExpr::Init(size_object, size);
  Py_IncRef(size_object);

  auto self = reinterpret_cast<Axis::Object *>(self_pyobject);
  self->id = id;
  self->size = size_object;
  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(std::to_string(static_cast<uint32_t>(type)).c_str());
  return 0;
}
}  // namespace pyascir

/** Operator */
namespace pyascir {
PyMemberDef Operator::members[] = {{"name", T_OBJECT_EX, offsetof(Operator::Object, name)},
                                   {"type", T_OBJECT_EX, offsetof(Operator::Object, type)},
                                   {nullptr}};

PyMethodDef Operator::methods[] = {{nullptr}};

PyTypeObject Operator::type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

void Operator::Dealloc(PyObject *self_pyobject) {
  auto self = reinterpret_cast<Operator::Object *>(self_pyobject);

  Py_XDECREF(self->name);
  Py_XDECREF(self->type);

  if (self->op != nullptr) {
    // May the derived operator class will change and delete the op
    delete self->op;
  }

  Py_TYPE(self)->tp_free(self_pyobject);
}

PyObject *Operator::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<Operator::Object *>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->type = nullptr;
  self->op = nullptr;

  return reinterpret_cast<PyObject *>(self);
}

int Operator::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)kwargs;
  auto self = reinterpret_cast<Operator::Object *>(self_pyobject);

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
void HintGraph::Dealloc(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);

  Py_XDECREF(self->name);
  Py_XDECREF(self);

  delete self->graph;

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *HintGraph::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<HintGraph::Object *>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->graph = nullptr;

  return reinterpret_cast<PyObject *>(self);
}

int HintGraph::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);

  self->name = PyUnicode_FromString("fused_graph");
  self->graph = new ge::AscGraph("fused_graph");
  return 0;
}

PyObject *HintGraph::CreateSize(PyObject *self_pyobject, PyObject *args) {
  char *size_var_name = nullptr;
  if (!PyArg_ParseTuple(args, "s", &size_var_name)) {
    return nullptr;
  }

  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
  auto expression = self->graph->CreateSizeVar(size_var_name);
  if (!expression.IsValid()) {
    return nullptr;
  }

  auto new_size_pyobject = SizeExpr::New(&SizeExpr::type, nullptr, nullptr);
  if (new_size_pyobject == nullptr) {
    return nullptr;
  }
  SizeExpr::Init(new_size_pyobject, expression);

  Py_INCREF(new_size_pyobject);
  return new_size_pyobject;
}

PyObject *HintGraph::CreateAxis(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)kwargs;
  char *name;
  PyObject *size;
  if (!PyArg_ParseTuple(args, "sO", &name, &size)) {
    PyErr_SetString(PyExc_TypeError, "Input type is invalid.");
    return nullptr;
  }
  auto tmp = SizeExpr::AsSizeExpr(size);

  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
  auto new_axis = self->graph->CreateAxis(name, SizeExpr::AsSizeExpr(size));
  auto axis_object = Axis::New(&Axis::type, nullptr, nullptr);
  if (axis_object == nullptr) {
    return nullptr;
  }
  Axis::Init(axis_object, new_axis.id, new_axis.size, new_axis.name.c_str(), new_axis.type);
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

PyObject *HintGraph::SetAxisMap(PyObject *self_pyobject, PyObject *args) {
  PyObject *axis_map_py;
  if (!PyArg_ParseTuple(args, "O", &axis_map_py)) {
    return nullptr;
  }
  std::map<ge::AxisId, vector<ge::AxisId>> axis_map;
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  while (PyDict_Next(axis_map_py, &pos, &key, &value) == kPythonSuccess) {
    if (PyObject_IsInstance(key, reinterpret_cast<PyObject *>(&Axis::type)) == kPythonSuccess) {
      auto key_axis = reinterpret_cast<Axis::Object *>(key);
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
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
  if (self->graph == nullptr) {
    return nullptr;
  }
  UpdateEquivalentAxes(axis_map, *self->graph);
  Py_RETURN_NONE;
}

PyObject *HintGraph::FromGraph(ge::AscGraph *graph) {
  auto graph_object = reinterpret_cast<HintGraph::Object *>(HintGraph::New(&HintGraph::type, nullptr, nullptr));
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
  return reinterpret_cast<PyObject *>(graph_object);
}

PyObject *HintGraph::GetInputNum(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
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

PyObject *HintGraph::GetOutputNum(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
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

PyObject *HintGraph::GetName(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
  if (self->graph == nullptr) {
    PyErr_SetString(PyExc_TypeError, "graph is nullptr.");
    return PyUnicode_FromString("");
  }
  return PyUnicode_FromString(self->graph->GetName().c_str());
}

PyObject *HintGraph::SetName(PyObject *self_pyobject, PyObject *args) {
  auto self = reinterpret_cast<HintGraph::Object *>(self_pyobject);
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

PyMemberDef HintGraph::members[] = {{"name", T_OBJECT_EX, offsetof(HintGraph::Object, name), 0, NULL}, {NULL}};

PyMethodDef HintGraph::methods[] = {
    {"create_size", reinterpret_cast<PyCFunction>(HintGraph::CreateSize), METH_VARARGS, "Create a size variable"},
    {"create_axis", reinterpret_cast<PyCFunction>(HintGraph::CreateAxis), METH_VARARGS | METH_KEYWORDS, "Create an axis"},
    {"set_axis_map", reinterpret_cast<PyCFunction>(HintGraph::SetAxisMap), METH_VARARGS, "Set graph axismap"},
    {"get_input_num", reinterpret_cast<PyCFunction>(HintGraph::GetInputNum), METH_NOARGS, "Get graph input num"},
    {"get_output_num", reinterpret_cast<PyCFunction>(HintGraph::GetOutputNum), METH_NOARGS, "Get graph output num"},
    {"get_name", reinterpret_cast<PyCFunction>(HintGraph::GetName), METH_NOARGS, "Get graph name"},
    {"set_name", reinterpret_cast<PyCFunction>(HintGraph::SetName), METH_VARARGS, "Set graph name"},
    {NULL}};

PyTypeObject HintGraph::type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** HintComputeGraph */
namespace pyascir {
void HintComputeGraph::Dealloc(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintComputeGraph::Object *>(self_pyobject);
  Py_XDECREF(self);
  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *HintComputeGraph::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<HintComputeGraph::Object *>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    GELOGE(ge::FAILED, "HintComputeGraph alloc fail");
    return nullptr;
  }

  self->compute_graph = nullptr;
  return reinterpret_cast<PyObject *>(self);
}

int HintComputeGraph::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<HintComputeGraph::Object *>(self_pyobject);
  self->compute_graph = std::make_shared<ge::ComputeGraph>("fused_graph");
  return 0;
}

PyObject *HintComputeGraph::GetInfo(PyObject *self_pyobject) {
  auto self = reinterpret_cast<HintComputeGraph::Object *>(self_pyobject);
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

PyMemberDef HintComputeGraph::members[] = {{nullptr}};
PyMethodDef HintComputeGraph::methods[] = {
  {"get_info", reinterpret_cast<PyCFunction>(HintComputeGraph::GetInfo), METH_NOARGS, "Get compute graph info"},
  {nullptr}};

PyTypeObject HintComputeGraph::type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** ShapeInfo */
namespace pyascir {
void ShapeInfo::Dealloc(PyObject *self_pyobject) {
  auto self = reinterpret_cast<ShapeInfo::Object *>(self_pyobject);

  self->shape_info.clear();

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *ShapeInfo::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  ShapeInfo::Object* self = reinterpret_cast<ShapeInfo::Object *>(type->tp_alloc(type, 0));
  if (self != nullptr) {
    self->shape_info = std::map<std::string, std::string>();
  }
  return (PyObject*)self;
}

int ShapeInfo::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)self_pyobject;
  (void)args;
  (void)kwargs;
  return 0;
}

PyMemberDef ShapeInfo::members[] = {{nullptr}};
PyMethodDef ShapeInfo::methods[] = {{nullptr}};

PyTypeObject ShapeInfo::type = {
    PyVarObject_HEAD_INIT(NULL, 0)
};
}  // namespace pyascir

/** ScheduleResult */
namespace pyascir {
void ScheduleResult::Dealloc(PyObject *self_pyobject) {
  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *ScheduleResult::New(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  (void)args;
  (void)kwargs;
  auto self = reinterpret_cast<ScheduleResult::Object *>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    return nullptr;
  }

  return reinterpret_cast<PyObject *>(self);
}

int32_t ScheduleResult::Init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)self_pyobject;
  (void)args;
  (void)kwargs;
  return 0;
}

PyMemberDef ScheduleResult::members[] = {{nullptr}};

PyGetSetDef ScheduleResult::GetSetters[] = {
    {"schedule_groups", (getter)ScheduleResult::_get_schedule_groups, nullptr, "schedule groups"},
    {nullptr} /* Sentinel */
};

PyMethodDef ScheduleResult::methods[] = {
    {"add_schedule_group", reinterpret_cast<PyCFunction>(ScheduleResult::_add_schedule_group), METH_VARARGS | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject ScheduleResult::type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

PyObject *ScheduleResult::FromScheduleResult(ascir::ScheduleResult &schedule_result) {
  auto object = reinterpret_cast<ScheduleResult::Object *>(ScheduleResult::New(&ScheduleResult::type, nullptr, nullptr));
  if (object == nullptr) {
    return nullptr;
  }

  object->schedule_result = std::move(schedule_result);
  Py_INCREF(object);
  return reinterpret_cast<PyObject *>(object);
}

PyObject *ScheduleResult::_add_schedule_group(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  (void)kwargs;
  PyObject *list_impl_graphs = nullptr;
  if (!PyArg_ParseTuple(args, "O", &list_impl_graphs)) {
    return PyErr_Format(PyExc_TypeError, "Expect one arg: a list of impl graphs.");
  }
  std::vector<ge::AscGraph> impl_graphs;
  for (Py_ssize_t i = 0; i < PyList_Size(list_impl_graphs); i++) {
    auto graph = (pyascir::HintGraph::Object *) PyList_GetItem(list_impl_graphs, i);
    if (!PyObject_IsInstance(reinterpret_cast<PyObject *>(graph), reinterpret_cast<PyObject *>(&pyascir::HintGraph::type))) {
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
  SizeExpr::NumberMethods.nb_add = SizeExpr::Add;
  SizeExpr::NumberMethods.nb_multiply = SizeExpr::Mul;
  SizeExpr::NumberMethods.nb_power = SizeExpr::Pow;
  SizeExpr::NumberMethods.nb_true_divide = SizeExpr::Div;
  // SizeExpr::type
  SizeExpr::type.tp_name = "SizeExpr";
  SizeExpr::type.tp_basicsize = sizeof(SizeExpr::Object);
  SizeExpr::type.tp_itemsize = 0;
  SizeExpr::type.tp_dealloc = SizeExpr::Dealloc;
  SizeExpr::type.tp_as_number = &SizeExpr::NumberMethods;
  SizeExpr::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  SizeExpr::type.tp_doc = "SizeExpr object";
  SizeExpr::type.tp_richcompare = SizeExpr::Compare;
  SizeExpr::type.tp_methods = nullptr;
  SizeExpr::type.tp_members = SizeExpr::members;
  SizeExpr::type.tp_init = SizeExpr::Init;
  SizeExpr::type.tp_new = SizeExpr::New;
  // Axis::type
  Axis::type.tp_name = "Axis";
  Axis::type.tp_basicsize = sizeof(Axis::Object);
  Axis::type.tp_itemsize = 0;
  Axis::type.tp_dealloc = Axis::Dealloc;
  Axis::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Axis::type.tp_doc = "Axis object";
  Axis::type.tp_methods = nullptr;
  Axis::type.tp_members = Axis::members;
  Axis::type.tp_init = nullptr;
  Axis::type.tp_new = Axis::New;
  // Operator::type
  Operator::type.tp_name = "Operator";
  Operator::type.tp_basicsize = sizeof(Operator::Object);
  Operator::type.tp_itemsize = 0;
  Operator::type.tp_dealloc = Operator::Dealloc;
  Operator::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Operator::type.tp_doc = "Operator.";
  Operator::type.tp_methods = Operator::methods;
  Operator::type.tp_members = Operator::members;
  Operator::type.tp_init = Operator::Init;
  Operator::type.tp_new = Operator::New;
  // HintGraph::type
  HintGraph::type.tp_name = "HintGraph";
  HintGraph::type.tp_basicsize = sizeof(HintGraph::Object);
  HintGraph::type.tp_itemsize = 0;
  HintGraph::type.tp_dealloc = HintGraph::Dealloc;
  HintGraph::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  HintGraph::type.tp_doc = "HintGraph object";
  HintGraph::type.tp_methods = HintGraph::methods;
  HintGraph::type.tp_members = HintGraph::members;
  HintGraph::type.tp_init = HintGraph::Init;
  HintGraph::type.tp_new = HintGraph::New;
  // HintComputeGraph::type
  HintComputeGraph::type.tp_name = "HintComputeGraph";
  HintComputeGraph::type.tp_basicsize = sizeof(HintComputeGraph::Object);
  HintComputeGraph::type.tp_itemsize = 0;
  HintComputeGraph::type.tp_dealloc = HintComputeGraph::Dealloc;
  HintComputeGraph::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  HintComputeGraph::type.tp_doc = "HintComputeGraph object";
  HintComputeGraph::type.tp_methods = HintComputeGraph::methods;
  HintComputeGraph::type.tp_members = HintComputeGraph::members;
  HintComputeGraph::type.tp_init = HintComputeGraph::Init;
  HintComputeGraph::type.tp_new = HintComputeGraph::New;
  // ShapeInfo::type
  ShapeInfo::type.tp_name = "ShapeInfo";
  ShapeInfo::type.tp_basicsize = sizeof(ShapeInfo::Object);
  ShapeInfo::type.tp_itemsize = 0;
  ShapeInfo::type.tp_dealloc = ShapeInfo::Dealloc;
  ShapeInfo::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ShapeInfo::type.tp_doc = "ShapeInfo object";
  ShapeInfo::type.tp_methods = ShapeInfo::methods;
  ShapeInfo::type.tp_members = ShapeInfo::members;
  ShapeInfo::type.tp_init = ShapeInfo::Init;
  ShapeInfo::type.tp_new = ShapeInfo::New;
  // ScheduleResult::type
  ScheduleResult::type.tp_name = "ScheduleResult";
  ScheduleResult::type.tp_basicsize = sizeof(ScheduleResult::Object);
  ScheduleResult::type.tp_itemsize = 0;
  ScheduleResult::type.tp_dealloc = ScheduleResult::Dealloc;
  ScheduleResult::type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  ScheduleResult::type.tp_doc = "ScheduleResult object";
  ScheduleResult::type.tp_methods = ScheduleResult::methods;
  ScheduleResult::type.tp_members = ScheduleResult::members;
  ScheduleResult::type.tp_getset = ScheduleResult::GetSetters;
  ScheduleResult::type.tp_init = ScheduleResult::Init;
  ScheduleResult::type.tp_new = ScheduleResult::New;
}
