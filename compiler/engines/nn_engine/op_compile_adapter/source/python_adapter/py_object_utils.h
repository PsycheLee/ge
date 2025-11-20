/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: py_object_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_PYTHON_ADAPTER_PY_OBJECT_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_PYTHON_ADAPTER_PY_OBJECT_UTILS_H_

#include <Python.h>
#include "tensor_engine/tbe_op_info.h"

namespace te {
namespace fusion {
class PyObjectUtils {
public:
    static PyObject *GenPySocInfo();
    static PyObject *GenPyOptionDict();
    static PyObject *GenPyOptionsInfo(const std::vector<ConstTbeOpInfoPtr> &tbeOpInfoVec);
    static bool GenPyOptionPair(const std::string &key, const std::string &val, PyObject *pySocParamDict);
    static PyObject *GenSuperKernelOptionsInfo(const std::map<std::string, std::string> &skOptions);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_PYTHON_ADAPTER_PY_OBJECT_UTILS_H_
