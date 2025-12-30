 /*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef __PYASCIR_COMMON_UTILS_H__
#define __PYASCIR_COMMON_UTILS_H__

#include <Python.h>
#include <string>
#include <vector>

namespace pyascir {
bool ShapeInfoDeserialize(const std::string to_be_deserialized, PyObject *py_obj);
bool OutputSymbolShapeDeserialize(PyObject *output_shape_obj, std::vector<std::vector<std::string>> &output_shape); 
bool ComputeGraphDeserialize(const std::string to_be_deserialized, PyObject* py_obj);
bool PyListToVector(PyObject *list, std::vector<std::string> &vec);
PyObject *UtilsDeserialize(PyObject *self_pyobject, PyObject *args, PyObject *kwds);
PyObject *UtilsDurationRecord(PyObject *self_pyobject, PyObject *args, PyObject *kwds);
PyObject *UtilsReportDurations(PyObject *self_pyobject, PyObject *args, PyObject *kwds);
}

#endif