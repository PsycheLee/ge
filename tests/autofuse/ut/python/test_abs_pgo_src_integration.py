# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib.util
import os
import sys
import types


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.realpath(__file__)))))
)
ABS_PATH = os.path.join(BASE_DIR, "tests/autofuse/ut/ascendc/compile/abs.py")


class _SimpleNamespace(object):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _DummyGraph(object):
    def create_size(self, name):
        return name

    def create_axis(self, name, size):
        return _SimpleNamespace(name=name, size=size)

    def set_inputs(self, value):
        return None

    def set_outputs(self, value):
        return None


class _DummyExpr(object):
    def __init__(self, value=None):
        self.value = value


class _DummyDTypes(object):
    float16 = "float16"


class _DummyOps(object):
    class Data:
        def __init__(self, name):
            self.y = _SimpleNamespace(dtype=None)

    class Output:
        def __init__(self, name):
            self.x = None

    class Load:
        def __init__(self, name):
            self.attr = _SimpleNamespace(sched=_SimpleNamespace(axis=None))
            self.x = None
            self.y = _SimpleNamespace(axis=None, size=None, strides=None)

    class Abs:
        def __init__(self, name):
            self.attr = _SimpleNamespace(sched=_SimpleNamespace(axis=None))
            self.x = None

    class Store:
        def __init__(self, name):
            self.attr = _SimpleNamespace(sched=_SimpleNamespace(axis=None))
            self.x = None
            self.y = _SimpleNamespace(axis=None, size=None, strides=None)


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def test_abs_py_passes_pgo_src_to_jit_compile(monkeypatch):
    captured = {}

    class _DummyAutofuser(object):
        def __init__(self, options):
            pass

        def schedule(self, graph):
            return "impl_graphs"

        def codegen(self, graph, impl_graphs, emit_pgo_src=False):
            captured["emit_pgo_src"] = emit_pgo_src
            return "op_proto", "tiling_def", "host_tiling", "op_kernel", "pgo_src"

    class _DummyAutofuserOptions(object):
        def __init__(self, **kwargs):
            pass

    ascir_module = _SimpleNamespace(
        HintGraph=lambda name: _DummyGraph(),
        SizeExpr=lambda value=None: _DummyExpr(value),
        dtypes=_DummyDTypes(),
        ops=_DummyOps(),
    )

    def fake_jit_compile(graph_name, tiling_def, host_tiling, op_kernel, argv, pgo_src=None):
        captured["jit_args"] = (graph_name, tiling_def, host_tiling, op_kernel, argv, pgo_src)

    _stub_module("pyautofuse", ascir=ascir_module, AutofuserOptions=_DummyAutofuserOptions, Autofuser=_DummyAutofuser)
    _stub_module("compile_adapter", jit_compile=fake_jit_compile)

    spec = importlib.util.spec_from_file_location("test_abs_module", ABS_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)

    assert captured["emit_pgo_src"] is True
    assert captured["jit_args"][-1] == "pgo_src"
