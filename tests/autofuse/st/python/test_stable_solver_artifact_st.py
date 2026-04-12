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
import multiprocessing
import os
import sys
import tempfile
import time
import types

import pytest


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))
PYTHON_DIR = os.path.join(BASE_DIR, "compiler/graph/optimize/autofuse/compiler/python")


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _load_compile_adapter_module():
    _stub_module("asc_op_compile_base")
    _stub_module("asc_op_compile_base.common")
    _stub_module("asc_op_compile_base.common.platform")
    _stub_module("asc_op_compile_base.common.platform.platform_info", get_soc_spec=lambda *args, **kwargs: None)
    _stub_module("tbe")
    _stub_module("tbe.common")
    _stub_module("tbe.common.buildcfg", get_current_build_config=lambda key: "")

    package = sys.modules.get("autofuse") or _stub_module("autofuse")
    ascendc_compile_module = types.ModuleType("autofuse.ascendc_compile")
    ascendc_compile_module.str2bool = lambda value: str(value).lower() in ("true", "1", "yes", "y")
    ascendc_compile_module.main = lambda *args, **kwargs: None
    package.ascendc_compile = ascendc_compile_module
    sys.modules["autofuse.ascendc_compile"] = ascendc_compile_module

    module_name = "autofuse.compile_adapter"
    module_path = os.path.join(PYTHON_DIR, "compile_adapter.py")
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def _prepare_worker(cache_dir, stable_version, stable_solver_files, result_queue):
    module = _load_compile_adapter_module()

    class _Completed(object):
        returncode = 0

    def fake_run(command, check=True):
        if command[0].endswith("bisheng"):
            time.sleep(0.3)
            output = command[command.index("-o") + 1]
            with open(output, "w") as file:
                file.write("obj")
        elif command[0] == "ar":
            output = command[2]
            with open(output, "w") as file:
                file.write("archive")
        return _Completed()

    module.subprocess.run = fake_run
    try:
        returned_version = module.prepare_stable_solver_artifact(cache_dir, stable_version, stable_solver_files)
        result_queue.put((os.getpid(), "ok", returned_version))
    except Exception as err:
        result_queue.put((os.getpid(), "err", str(err)))


def test_prepare_stable_solver_artifact_reuses_ready_result_across_processes():
    cache_dir = tempfile.mkdtemp(prefix="stable-solver-st-")
    stable_version = "stable_solver_v_concurrency"
    stable_solver_files = {
        "tiling_solver_types.h": "struct StableSolverInput { int x; };\n",
        "tiling_solver_class.h": "#include \"tiling_solver_types.h\"\nclass StableSolver {};\n",
        "tiling_solver_func.cpp": "#include \"tiling_solver_class.h\"\nint StableSolve() { return 0; }\n",
    }

    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    proc1 = ctx.Process(target=_prepare_worker, args=(cache_dir, stable_version, stable_solver_files, result_queue))
    proc2 = ctx.Process(target=_prepare_worker, args=(cache_dir, stable_version, stable_solver_files, result_queue))

    proc1.start()
    time.sleep(0.05)
    proc2.start()

    proc1.join(30)
    proc2.join(30)

    assert proc1.exitcode == 0
    assert proc2.exitcode == 0

    results = [result_queue.get(timeout=5), result_queue.get(timeout=5)]
    assert all(item[1] == "ok" for item in results)
    assert all(item[2] == stable_version for item in results)

    module = _load_compile_adapter_module()
    assert os.path.exists(module.get_stable_solver_ready_flag(cache_dir, stable_version))
    assert os.path.exists(module.get_stable_solver_lib(cache_dir, stable_version))
    assert not os.path.exists(module.get_stable_solver_failed_flag(cache_dir, stable_version))
