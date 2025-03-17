#ifndef __PYASCIR_TYPES_H__
#define __PYASCIR_TYPES_H__

#include <Python.h>
#include <structmember.h>

#include "ascend_ir.h"
#include "graph/symbolic.h"
#include "schedule_result.h"

namespace pyascir {
class SizeExpr {
 public:
  struct Object {
    PyObject_HEAD ge::Expression *expression;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyNumberMethods NumberMethods;

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, const ge::Expression &expr);
  static PyObject *FromSizeExpr(const ge::Expression &expr);
  static const ge::Expression AsSizeExpr(PyObject *obj);
  static PyObject *_add(PyObject *self, PyObject *args);
  static PyObject *_mul(PyObject *self, PyObject *args);
  static PyObject *_div(PyObject *self, PyObject *args);
  static PyObject *_pow(PyObject *self, PyObject *args, PyObject *modulo);
  static PyObject *_compare(PyObject *self, PyObject *other, int op);
};

class Axis {
 public:
  struct Object {
    PyObject_HEAD

    int id;
    PyObject *size;
    PyObject *name;
    PyObject *type;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, int id, const ge::Expression& size, const char *name, ge::Axis::Type type);
};

class Operator {
 public:
  struct Object {
    PyObject_HEAD

    PyObject *name;
    PyObject *type;
    ge::Operator* op;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, PyObject* args, PyObject* kwargs);
};

class HintGraph {
 public:
  struct Object {
    PyObject_HEAD

    PyObject *name;
    ge::AscGraph* graph;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject* self_pyobject);
  static PyObject* _new(PyTypeObject* type, PyObject* args, PyObject* kwargs);
  static int _init(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
  static PyObject* _create_size(PyObject* self_pyobject, PyObject* args);
  static PyObject* _create_axis(PyObject* self_pyobject, PyObject* args, PyObject *kwargs);
  static PyObject* _set_axis_map(PyObject* self_pyobject, PyObject* args);
  static PyObject* FromGraph(ge::AscGraph* graph);
  static PyObject* get_input_num(PyObject *self_pyobject);
  static PyObject* get_output_num(PyObject *self_pyobject);
  static PyObject* get_name(PyObject *self_pyobject);
  static PyObject* set_name(PyObject* self_pyobject, PyObject* args);
};

class HintComputeGraph {
 public:
  struct Object {
    PyObject_HEAD

    ge::ComputeGraphPtr compute_graph;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject* self_pyobject);
  static PyObject* _new(PyTypeObject* type, PyObject* args, PyObject* kwargs);
  static int _init(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
  static PyObject* get_info(PyObject *self_pyobject);
};

class ShapeInfo {
 public:
  struct Object {
    PyObject_HEAD
    std::map<std::string, std::string> shape_info;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject* self_pyobject);
  static PyObject* _new(PyTypeObject* type, PyObject* args, PyObject* kwargs);
  static int _init(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
};

class ScheduleResult {
 public:
  struct Object {
    PyObject_HEAD
    ascir::ScheduleResult schedule_result;
  };

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];
  static PyGetSetDef GetSetters[];

  static PyObject* FromScheduleResult(ascir::ScheduleResult &schedule_result);
  static void _dealloc(PyObject* self_pyobject);
  static PyObject* _new(PyTypeObject* type, PyObject* args, PyObject* kwargs);
  static int32_t _init(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
  static PyObject* _add_schedule_group(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
  static PyObject* _get_schedule_groups(PyObject* self_pyobject);
};
}

#endif
