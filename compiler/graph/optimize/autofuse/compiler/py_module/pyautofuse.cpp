#include <Python.h>

#include "optimize.h"
#include "codegen.h"

#include "pyascir.h"
#include "pyascir_types.h"
#include "ascgen_log.h"

namespace pyascir {
namespace {
void AssignDefaultIoIndex(ge::AscGraph &graph) {
  int32_t data_index = 0;
  int32_t output_index = 0;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() == "Data") {
      auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
      attr.SetIndex(data_index++);
    } else if (node->GetType() == "Output") {
      node->attr.ir_attr = ge::AscDataIrAttrDef().Clone();
      auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
      attr.SetIndex(output_index++);
    } else {
    }
  }
}
}  // namespace
class AutofuserOptions {
public:
  struct Object {
    PyObject_HEAD

    optimize::OptimizerOptions* optimizer;
    codegen::CodegenOptions* codegen;
  };

  static PyTypeObject Type;
  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
  static int _init(PyObject *self, PyObject *args, PyObject *kwds);
};

PyTypeObject AutofuserOptions::Type = {
  PyVarObject_HEAD_INIT(NULL, 0)
};

void AutofuserOptions::_dealloc(PyObject *self) {
  auto self_ = (AutofuserOptions::Object *)self;

  delete self_->optimizer;
  delete self_->codegen;

  Py_TYPE(self)->tp_free(self);
}

PyObject *AutofuserOptions::_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
  auto self = (AutofuserOptions::Object*)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->optimizer = nullptr;
  self->codegen = nullptr;

  return (PyObject*)self;
}

int AutofuserOptions::_init(PyObject *self, PyObject *args, PyObject *kwds)
{
  auto self_ = (AutofuserOptions::Object*)self;

  self_->optimizer = new optimize::OptimizerOptions();
  if (self_->optimizer == nullptr) {
    PyErr_SetString(PyExc_MemoryError, "Failed to allocate memory for optimizer options");
    return -1;
  }

  self_->codegen = new codegen::CodegenOptions();
  if (self_->codegen == nullptr) {
    delete self_->optimizer;
    PyErr_SetString(PyExc_MemoryError, "Failed to allocate memory for codegen options");
    return -1;
  }

  if (kwds != nullptr) {
    PyObject *tiling_lib_path_kwarg = PyDict_GetItemString(kwds, "tiling_lib_path");
    PyObject *tiling_lib_codegen_symbol_kwarg = PyDict_GetItemString(kwds, "tiling_lib_codegen_symbol");

    if (tiling_lib_path_kwarg!= nullptr && PyUnicode_Check(tiling_lib_path_kwarg)) {
      Py_ssize_t tiling_lib_path_len;
      const char* tiling_lib_path = PyUnicode_AsUTF8AndSize(tiling_lib_path_kwarg, &tiling_lib_path_len);
      self_->codegen->tiling_lib_path = std::string(tiling_lib_path, tiling_lib_path_len);
    }

    if (tiling_lib_codegen_symbol_kwarg!= nullptr && PyUnicode_Check(tiling_lib_codegen_symbol_kwarg)) {
      Py_ssize_t tiling_lib_codegen_symbol_len;
      const char* tiling_lib_codegen_symbol = PyUnicode_AsUTF8AndSize(tiling_lib_codegen_symbol_kwarg, &tiling_lib_codegen_symbol_len);
      self_->codegen->tiling_lib_codegen_symbol = std::string(tiling_lib_codegen_symbol, tiling_lib_codegen_symbol_len);
    }
  }

  return 0;
}


class Autofuser {
 public:
  struct Object {
    PyObject_HEAD

    optimize::Optimizer* optimizer;
    codegen::Codegen* codegen;
  };

  static PyTypeObject Type;
  static PyMethodDef Methods[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
  static int _init(PyObject *self, PyObject *args, PyObject *kwds);

  static PyObject* autofuse(PyObject *self, PyObject *args, PyObject *kwds);
  static PyObject* codegen(PyObject *self, PyObject *args, PyObject *kwds);
};

PyMethodDef Autofuser::Methods[] = {
  {"autofuse", (PyCFunction)Autofuser::autofuse, METH_VARARGS | METH_KEYWORDS, NULL},
  {"codegen", (PyCFunction)Autofuser::codegen, METH_VARARGS | METH_KEYWORDS, NULL},
  {NULL, NULL, 0, NULL}
};

PyTypeObject Autofuser::Type = {
  PyVarObject_HEAD_INIT(NULL, 0)
};

void Autofuser::_dealloc(PyObject *self) {
  auto self_ = (Autofuser::Object *)self;

  delete self_->optimizer;
  delete self_->codegen;

  Py_TYPE(self)->tp_free(self);
}

PyObject *Autofuser::_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
  auto self = (Autofuser::Object*)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->optimizer = nullptr;
  self->codegen = nullptr;

  return (PyObject *)self;
}

int Autofuser::_init(PyObject *self, PyObject *args, PyObject *kwds) {
  auto self_ = (Autofuser::Object *)self;

  AutofuserOptions::Object* options = nullptr;
  if (!PyArg_ParseTuple(args, "O!", &AutofuserOptions::Type, &options)) {
    return -1;
  }

  self_->optimizer = new optimize::Optimizer(*options->optimizer);
  if (self_->optimizer == nullptr) {
    return -1;
  }

  self_->codegen = new codegen::Codegen(*options->codegen);
  if (self_->codegen == nullptr) {
    delete self_->optimizer;
    return -1;
  };

  return 0;
}

PyObject *Autofuser::autofuse(PyObject *self, PyObject *args, PyObject *kwds) {
  auto self_ = (Autofuser::Object *)self;

  pyascir::HintGraph::Object* hint_graph = nullptr;
  if (!PyArg_ParseTuple(args, "O!", &pyascir::HintGraph::Type, &hint_graph)) {
    return PyErr_Format(PyExc_ValueError, "autofuse requires a hint graph");
  }

  std::vector<ascir::ScheduleResult> schedule_results;
  try {
    if (hint_graph->graph == nullptr) {
      throw std::runtime_error("hint_graph is nullptr.");
    }
    AssignDefaultIoIndex(*hint_graph->graph);
    self_->optimizer->Optimize(*hint_graph->graph, schedule_results);
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  PyObject* ret_schedule_results = PyList_New(0);
  for (auto &schedule_result : schedule_results) {
    PyList_Append(ret_schedule_results, pyascir::ScheduleResult::FromScheduleResult(schedule_result));
  }

  return ret_schedule_results;
}

PyObject *Autofuser::codegen(PyObject *self, PyObject *args, PyObject *kwds) {
  auto self_ = (Autofuser::Object *)self;

  PyObject *hint_graph_obj = nullptr;
  PyObject *list_result_result = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &hint_graph_obj, &list_result_result)) {
    return PyErr_Format(PyExc_ValueError, "codegen requires a list of schedule result");
  }

  if (!PyObject_IsInstance(hint_graph_obj, (PyObject *)&pyascir::HintGraph::Type)) {
      return PyErr_Format(PyExc_ValueError, "codegen requires a hint graph");
  }
  auto hint_graph = (pyascir::HintGraph::Object *)hint_graph_obj;

  std::vector<ascir::ScheduleResult> schedule_results;
  for (int i = 0; i < PyList_Size(list_result_result); i++) {
    auto schedule_result = (pyascir::ScheduleResult::Object *)PyList_GetItem(list_result_result, i);
    if (!PyObject_IsInstance((PyObject*)schedule_result, (PyObject *)&pyascir::ScheduleResult::Type)) {
        return PyErr_Format(PyExc_ValueError, "codegen requires a list of impl graphs");
    }

    schedule_results.emplace_back(schedule_result->schedule_result);
  }

  codegen::CodegenResult result;
  try {
    if (self_->codegen->Generate(*hint_graph->graph, schedule_results, result)) {
      ERROR_PRINT("Codegen generate kernel failed");
    }
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  return Py_BuildValue("ssss", result.proto.c_str(), result.tiling_data.c_str(), result.tiling.c_str(), result.kernel.c_str());
}

class Schedule {
 public:
  struct Object {
    PyObject_HEAD
    optimize::Optimizer* optimizer;
  };

  static PyTypeObject Type;
  static PyMethodDef Methods[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
  static int _init(PyObject *self, PyObject *args, PyObject *kwds);

  static PyObject* schedule(PyObject *self, PyObject *args, PyObject *kwds);
  static PyObject* scheduleV2(PyObject *self, PyObject *args, PyObject *kwds);
};

PyMethodDef Schedule::Methods[] = {
  {"schedule", (PyCFunction)Schedule::schedule, METH_VARARGS | METH_KEYWORDS, NULL},
  {"scheduleV2", (PyCFunction)Schedule::scheduleV2, METH_VARARGS | METH_KEYWORDS, NULL},
  {NULL, NULL, 0, NULL}
};

PyTypeObject Schedule::Type = {
  PyVarObject_HEAD_INIT(NULL, 0)
};

void Schedule::_dealloc(PyObject *self_pyobject) {
  auto self = (Schedule::Object *)self_pyobject;

  delete self->optimizer;

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *Schedule::_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
  auto self = (Schedule::Object*)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }
  self->optimizer = nullptr;

  return (PyObject *)self;
}

int Schedule::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (Schedule::Object *)self_pyobject;
  auto options = new optimize::OptimizerOptions();
  self->optimizer = new optimize::Optimizer(*options);
  if (self->optimizer == nullptr) {
    return -1;
  }

  return 0;
}

PyObject *Schedule::schedule(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (Schedule::Object *)self_pyobject;

  pyascir::HintGraph::Object* hint_graph = nullptr;
  if (!PyArg_ParseTuple(args, "O!", &pyascir::HintGraph::Type, &hint_graph)) {
    return PyErr_Format(PyExc_ValueError, "Schedule requires a hint graph");
  }
  std::vector<ascir::ScheduleResult> schedule_results;
  try {
    if (hint_graph->graph == nullptr) {
      throw std::runtime_error("hint_graph is nullptr.");
    }
    AssignDefaultIoIndex(*hint_graph->graph);
    self->optimizer->Optimize(*hint_graph->graph, schedule_results);
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  PyObject* ret_schedule_results = PyList_New(0);
  for (auto &schedule_result : schedule_results) {
    PyList_Append(ret_schedule_results, pyascir::ScheduleResult::FromScheduleResult(schedule_result));
  }

  return ret_schedule_results;
}

PyObject *Schedule::scheduleV2(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (Schedule::Object *)self_pyobject;

  pyascir::HintComputeGraph::Object* hint_compute_graph = nullptr;
  if (!PyArg_ParseTuple(args, "O!", &pyascir::HintComputeGraph::Type, &hint_compute_graph)) {
    return PyErr_Format(PyExc_ValueError, "Schedule requires a hint compute graph");
  }

  std::vector<ascir::ScheduleResult> schedule_results;
  PyObject* hint_graph_obj = pyascir::HintGraph::_new(&pyascir::HintGraph::Type, nullptr, nullptr);
  if (hint_graph_obj == nullptr) {
    throw std::runtime_error("HintGraph new fail.");
  }

  try {
    if (hint_compute_graph->compute_graph == nullptr) {
      throw std::runtime_error("compute_graph is nullptr.");
    }
    if (pyascir::HintGraph::_init(hint_graph_obj, nullptr, nullptr) < 0) {
      Py_DECREF(hint_graph_obj);
      throw std::runtime_error("HintGraph init fail.");
    }
    auto hint_graph = (pyascir::HintGraph::Object *)hint_graph_obj;
    self->optimizer->Optimize(hint_compute_graph->compute_graph, *(hint_graph->graph), schedule_results);
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  PyObject* ret_schedule_results = PyList_New(0);
  for (auto &schedule_result : schedule_results) {
    PyList_Append(ret_schedule_results, pyascir::ScheduleResult::FromScheduleResult(schedule_result));
  }

  return Py_BuildValue("OO", ret_schedule_results, hint_graph_obj);
}

class CodeGen {
 public:
  struct Object {
    PyObject_HEAD
    codegen::Codegen* codegen;
  };

  static PyTypeObject Type;
  static PyMethodDef Methods[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
  static int _init(PyObject *self, PyObject *args, PyObject *kwds);

  static PyObject* device_code_generator(PyObject *self, PyObject *args, PyObject *kwds);
  static PyObject* host_code_generator(PyObject *self, PyObject *args, PyObject *kwds);
};

PyMethodDef CodeGen::Methods[] = {
  {"device_code_generator", (PyCFunction)CodeGen::device_code_generator, METH_VARARGS | METH_KEYWORDS, NULL},
  {"host_code_generator", (PyCFunction)CodeGen::host_code_generator, METH_VARARGS | METH_KEYWORDS, NULL},
  {NULL, NULL, 0, NULL}
};

PyTypeObject CodeGen::Type = {
  PyVarObject_HEAD_INIT(NULL, 0)
};

void CodeGen::_dealloc(PyObject *self_pyobject) {
  auto self = (CodeGen::Object *)self_pyobject;

  delete self->codegen;

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *CodeGen::_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
  auto self = (CodeGen::Object*)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }
  self->codegen = nullptr;

  return (PyObject *)self;
}

int CodeGen::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (CodeGen::Object *)self_pyobject;
  auto options = new codegen::CodegenOptions();

  if (kwds != nullptr) {
    PyObject *tiling_lib_path_kwarg = PyDict_GetItemString(kwds, "tiling_lib_path");
    PyObject *tiling_lib_codegen_symbol_kwarg = PyDict_GetItemString(kwds, "tiling_lib_codegen_symbol");

    if (tiling_lib_path_kwarg!= nullptr && PyUnicode_Check(tiling_lib_path_kwarg)) {
      Py_ssize_t tiling_lib_path_len;
      const char* tiling_lib_path = PyUnicode_AsUTF8AndSize(tiling_lib_path_kwarg, &tiling_lib_path_len);
      options->tiling_lib_path = std::string(tiling_lib_path, tiling_lib_path_len);
    }

    if (tiling_lib_codegen_symbol_kwarg!= nullptr && PyUnicode_Check(tiling_lib_codegen_symbol_kwarg)) {
      Py_ssize_t tiling_lib_codegen_symbol_len;
      const char* tiling_lib_codegen_symbol = PyUnicode_AsUTF8AndSize(tiling_lib_codegen_symbol_kwarg, &tiling_lib_codegen_symbol_len);
      options->tiling_lib_codegen_symbol = std::string(tiling_lib_codegen_symbol, tiling_lib_codegen_symbol_len);
    }
  }

  self->codegen = new codegen::Codegen(*options);
  if (self->codegen == nullptr) {
    return -1;
  };

  return 0;
}

PyObject *CodeGen::device_code_generator(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (CodeGen::Object *)self_pyobject;

  PyObject *hint_graph_obj = nullptr;
  PyObject *list_result_result = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &hint_graph_obj, &list_result_result)) {
    return PyErr_Format(PyExc_ValueError, "codegen param parse failed");
  }

  if (!PyObject_IsInstance(hint_graph_obj, (PyObject *)&pyascir::HintGraph::Type)) {
    return PyErr_Format(PyExc_ValueError, "codegen requires a hint graph");
  }
  auto hint_graph = (pyascir::HintGraph::Object *)hint_graph_obj;

  std::vector<ascir::ScheduleResult> schedule_results;
  for (int i = 0; i < PyList_Size(list_result_result); i++) {
    auto schedule_result = (pyascir::ScheduleResult::Object *)PyList_GetItem(list_result_result, i);
    if (!PyObject_IsInstance((PyObject*)schedule_result, (PyObject *)&pyascir::ScheduleResult::Type)) {
      return PyErr_Format(PyExc_ValueError, "codegen requires a list of impl graphs");
    }
    schedule_results.emplace_back(schedule_result->schedule_result);
  }

  std::string tiling_data, kernel;
  try {
    tiling_data = self->codegen->GenerateTilingData(*(hint_graph->graph), schedule_results);
    if (self->codegen->GenerateKernel(*(hint_graph->graph), schedule_results, kernel)) {
      ERROR_PRINT("Codegen generate kernel failed");
    }
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  return Py_BuildValue("ss", tiling_data.c_str(), kernel.c_str());
}

PyObject *CodeGen::host_code_generator(PyObject *self_pyobject, PyObject *args, PyObject *kwds) {
  auto self = (CodeGen::Object *)self_pyobject;

  PyObject *hint_graph_obj = nullptr;
  PyObject *list_result_result = nullptr;
  PyObject *shape_info_obj = nullptr;
  PyObject *output_shape_obj = nullptr;
  std::string tiling, infer_shape, get_kernel;
  const char* kernel_path = nullptr;
  const char* json_path = nullptr;
  if (!PyArg_ParseTuple(args, "OOOOss", &hint_graph_obj, &list_result_result, &shape_info_obj,
                        &output_shape_obj, &kernel_path, &json_path)) {
    return PyErr_Format(PyExc_ValueError, "codegen param parse failed");
  }

  if (!PyObject_IsInstance(hint_graph_obj, (PyObject *)&pyascir::HintGraph::Type)) {
    return PyErr_Format(PyExc_ValueError, "codegen requires a hint graph");
  }

  if (shape_info_obj == Py_None) {
    WARNING_PRINT("host_code_generator shape info is none");
  } else if (!PyObject_IsInstance(shape_info_obj, (PyObject *)&pyascir::ShapeInfo::Type)) {
    return PyErr_Format(PyExc_ValueError, "host_code_generator shape info type invalid");
  }
  auto hint_graph = (pyascir::HintGraph::Object *)hint_graph_obj;

  std::vector<ascir::ScheduleResult> schedule_results;
  for (int i = 0; i < PyList_Size(list_result_result); i++) {
    auto schedule_result = (pyascir::ScheduleResult::Object *)PyList_GetItem(list_result_result, i);
    if (!PyObject_IsInstance((PyObject*)schedule_result, (PyObject *)&pyascir::ScheduleResult::Type)) {
      return PyErr_Format(PyExc_ValueError, "codegen requires a list of impl graphs");
    }
    schedule_results.emplace_back(schedule_result->schedule_result);
  }

  std::vector<std::string> output_shape;
  for (Py_ssize_t i = 0; i < PyList_Size(output_shape_obj); ++i) {
    PyObject* item = PyList_GetItem(output_shape_obj, i);
    if (!item) {
      PyErr_SetString(PyExc_RuntimeError, "Failed to get list item");
      return nullptr;
    }

    if (!PyUnicode_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "output_shape items must be strings");
      return nullptr;
    }

    const char* item_str = PyUnicode_AsUTF8(item);
    if (!item_str) {
      PyErr_SetString(PyExc_RuntimeError, "Failed to convert item to UTF-8 string");
      return nullptr;
    }
    output_shape.push_back(std::string(item_str));
  }
  try {
    if (shape_info_obj != nullptr) {
      auto shape = (pyascir::ShapeInfo::Object *)shape_info_obj;
      tiling = self->codegen->GenerateTiling(*(hint_graph->graph), schedule_results, shape->shape_info);
    } else {
      std::map<std::string, std::string> empty_shape;
      tiling = self->codegen->GenerateTiling(*(hint_graph->graph), schedule_results, empty_shape);
    }
    infer_shape = ""; // todo infer_shape code
    get_kernel = self->codegen->GenGetKernelAndJson(kernel_path, json_path);
  } catch (const std::runtime_error &e) {
    std::cerr << "Caught a runtime_error: " << e.what() << std::endl;
  }

  return Py_BuildValue("sss", tiling.c_str(), infer_shape.c_str(), get_kernel.c_str());
}
}

static PyModuleDef PyAutofuseModule = {
  PyModuleDef_HEAD_INIT,
  "autofuse",
  "Autofuse module",
  -1,
};

void pyautofuse_type_init() {
  using namespace pyascir;
  // AutofuserOptions::Type
  AutofuserOptions::Type.tp_name = "AutofuserOptions";
  AutofuserOptions::Type.tp_basicsize = sizeof(AutofuserOptions::Object);
  AutofuserOptions::Type.tp_itemsize = 0;
  AutofuserOptions::Type.tp_dealloc = AutofuserOptions::_dealloc;
  AutofuserOptions::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  AutofuserOptions::Type.tp_doc = "AutofuserOptions";
  AutofuserOptions::Type.tp_members = nullptr;
  AutofuserOptions::Type.tp_init = AutofuserOptions::_init;
  AutofuserOptions::Type.tp_new = AutofuserOptions::_new;
  // Autofuser::Type
  Autofuser::Type.tp_name = "Autofuser";
  Autofuser::Type.tp_basicsize = sizeof(Autofuser::Object);
  Autofuser::Type.tp_itemsize = 0;
  Autofuser::Type.tp_dealloc = Autofuser::_dealloc;
  Autofuser::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Autofuser::Type.tp_doc = "Autofuser";
  Autofuser::Type.tp_methods = Autofuser::Methods;
  Autofuser::Type.tp_members = nullptr;
  Autofuser::Type.tp_init = Autofuser::_init;
  Autofuser::Type.tp_new = Autofuser::_new;
  // Schedule::Type
  Schedule::Type.tp_name = "Schedule";
  Schedule::Type.tp_basicsize = sizeof(Schedule::Object);
  Schedule::Type.tp_itemsize = 0;
  Schedule::Type.tp_dealloc = Schedule::_dealloc;
  Schedule::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  Schedule::Type.tp_doc = "Schedule";
  Schedule::Type.tp_methods = Schedule::Methods;
  Schedule::Type.tp_members = nullptr;
  Schedule::Type.tp_init = Schedule::_init;
  Schedule::Type.tp_new = Schedule::_new;
  // CodeGen::Type
  CodeGen::Type.tp_name = "CodeGen";
  CodeGen::Type.tp_basicsize = sizeof(CodeGen::Object);
  CodeGen::Type.tp_itemsize = 0;
  CodeGen::Type.tp_dealloc = CodeGen::_dealloc;
  CodeGen::Type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
  CodeGen::Type.tp_doc = "CodeGen";
  CodeGen::Type.tp_methods = CodeGen::Methods;
  CodeGen::Type.tp_members = nullptr;
  CodeGen::Type.tp_init = CodeGen::_init;
  CodeGen::Type.tp_new = CodeGen::_new;
}

PyMODINIT_FUNC PyInit_pyautofuse(void) {
  pyautofuse_type_init();
  pyascir_type_init();
  pyascir_types_type_init();

  auto pyautofuse_module = PyModule_Create(&PyAutofuseModule);
  if (pyautofuse_module == NULL) {
    return NULL;
  }

  auto pyascir_module = PyInit_ascir();
  if (pyascir_module == nullptr) {
    Py_DECREF(pyautofuse_module);
    return NULL;
  }
  PyModule_AddObject(pyautofuse_module, "ascir", pyascir_module);

  if (PyType_Ready(&pyascir::AutofuserOptions::Type) < 0) {
    Py_DECREF(pyautofuse_module);
    Py_DECREF(pyascir_module);
    return nullptr;
  };
  PyModule_AddObject(pyautofuse_module, "AutofuserOptions", (PyObject*)&pyascir::AutofuserOptions::Type);

  if (PyType_Ready(&pyascir::Autofuser::Type) < 0) {
    Py_DECREF(pyautofuse_module);
    Py_DECREF(pyascir_module);
    return nullptr;
  }
  PyModule_AddObject(pyautofuse_module, "Autofuser", (PyObject*)&pyascir::Autofuser::Type);

  if (PyType_Ready(&pyascir::Schedule::Type) < 0) {
    Py_DECREF(pyautofuse_module);
    Py_DECREF(pyascir_module);
    return nullptr;
  }
  PyModule_AddObject(pyautofuse_module, "Schedule", (PyObject*)&pyascir::Schedule::Type);

  if (PyType_Ready(&pyascir::CodeGen::Type) < 0) {
    Py_DECREF(pyautofuse_module);
    Py_DECREF(pyascir_module);
    return nullptr;
  }
  PyModule_AddObject(pyautofuse_module, "CodeGen", (PyObject*)&pyascir::CodeGen::Type);

  return pyautofuse_module;
}
