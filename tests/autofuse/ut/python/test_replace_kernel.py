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

import pytest


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.realpath(__file__)))))
)
PYTHON_DIR = os.path.join(BASE_DIR, "compiler/graph/optimize/autofuse/compiler/python")
MODULE_NAME = "autofuse.compiler.python.asc_codegen_compile"
MODULE_PATH = os.path.join(PYTHON_DIR, "asc_codegen_compile.py")


class _SimpleNamespace(object):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _DummyLogger(object):
    @staticmethod
    def info(*args, **kwargs):
        return None

    @staticmethod
    def error(*args, **kwargs):
        return None

    @staticmethod
    def warning(*args, **kwargs):
        return None


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


@pytest.fixture(scope="module")
def asc_codegen_compile_module():
    _stub_module("tbe")
    _stub_module("tbe.common")
    _stub_module("tbe.common.buildcfg", get_current_build_config=lambda: {})
    _stub_module("tbe.common.utils")
    _stub_module("tbe.common.utils.log", info=_DummyLogger.info, error=_DummyLogger.error, warning=_DummyLogger.warning)
    _stub_module("tbe.common.utils.op_tiling", do_op_tiling=lambda *args, **kwargs: None)
    _stub_module("tbe.common.context", get_context=lambda: _SimpleNamespace(get_compile_info=lambda: {}))
    _stub_module("tbe.tikcpp")
    _stub_module("tbe.tikcpp.compile_op",
                 CommonUtility=_SimpleNamespace(print_compile_log=lambda *args, **kwargs: None),
                 AscendCLogLevel=_SimpleNamespace(LOG_ERROR="error", LOG_DEBUG="debug", LOG_WARNING="warning"))
    _stub_module("tbe.tikcpp.get_op_tiling", TilingInfo=object, _change_param_name_to_name=lambda *args, **kwargs: None,
                 gen_static_shape_v2=lambda *args, **kwargs: None)
    sys.modules["tbe.tikcpp"].OpInfo = object
    _stub_module("asc_op_compile_base")
    _stub_module("asc_op_compile_base.common")
    _stub_module("asc_op_compile_base.common.platform")
    _stub_module("asc_op_compile_base.common.platform.platform_info", get_soc_spec=lambda *args, **kwargs: None)

    package = _stub_module("autofuse")
    compiler_pkg = _stub_module("autofuse.compiler")
    python_pkg = _stub_module("autofuse.compiler.python")
    package.compiler = compiler_pkg
    compiler_pkg.python = python_pkg

    package_prefix = MODULE_NAME.rsplit('.', 1)[0]
    _stub_module(package_prefix + ".pyautofuse", Schedule=object, CodeGen=object, ascir=_SimpleNamespace())
    _stub_module(package_prefix + ".ascbc_kernel_compile",
                 ascbc_kernel_compile=lambda *args, **kwargs: ("kernel.o", "kernel.json"),
                 camel_to_snake=lambda value: value)
    _stub_module(package_prefix + ".compile_adapter",
                 get_pgo_env_flag=lambda: False,
                 get_pgo_topn=lambda: 5,
                 append_stable_solver_args=lambda *args, **kwargs: None)

    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    sys.modules[MODULE_NAME] = module
    return module


def test_get_replace_kernel_root_returns_none_when_env_is_missing(monkeypatch, asc_codegen_compile_module):
    monkeypatch.delenv("AUTOFUSE_DFX_FLAGS", raising=False)
    assert asc_codegen_compile_module.get_replace_kernel_root() is None


def test_replace_device_kernel_replaces_exact_kernel_file(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    device_build_dir = tmpdir.ensure("build", "device", dir=True)

    replace_root.join("demo_graph_op_kernel.cpp").write("new device kernel")
    dst = device_build_dir.join("demo_graph_op_kernel.cpp")
    dst.write("old device kernel")

    asc_codegen_compile_module.replace_device_kernel(str(replace_root), str(device_build_dir), "demo_graph")

    assert dst.read() == "new device kernel"


def test_replace_host_files_replaces_host_tiling_group_and_removes_stale_files(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.ensure("a", "b", "whatever", dir=True)
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")
    source_dir.join("demo_graph_tiling_func_1.cpp").write("new1")
    host_build_dir.join("demo_graph_tiling_func_old.cpp").write("stale")

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    host_files = sorted([path.basename for path in host_build_dir.visit(fil="demo_graph*tiling_func*.cpp")])
    assert host_files == ["demo_graph_tiling_func_0.cpp", "demo_graph_tiling_func_1.cpp"]


def test_find_host_replace_source_dir_raises_when_multiple_dirs_match(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    dir1 = replace_root.mkdir("x")
    dir2 = replace_root.mkdir("y")
    dir1.join("demo_graph_tiling_func_a.cpp").write("a")
    dir2.join("demo_graph_tiling_func_b.cpp").write("b")

    with pytest.raises(RuntimeError):
        asc_codegen_compile_module.find_host_replace_source_dir(str(replace_root), "demo_graph")


def test_replace_host_files_allows_missing_optional_headers(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.mkdir("nested")
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert host_build_dir.join("demo_graph_tiling_func_0.cpp").read() == "new0"
    assert not host_build_dir.join("autofuse_tiling_data.h").check()
    assert not host_build_dir.join("autofuse_tiling_func_common.h").check()



def test_replace_host_files_skips_same_file_copy_when_source_is_host_dir(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    host_build_dir = replace_root.ensure("host", dir=True)
    host_build_dir.join("demo_graph_tiling_func_0.cpp").write("same cpp")
    host_build_dir.join("autofuse_tiling_data.h").write("same header")

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert host_build_dir.join("demo_graph_tiling_func_0.cpp").read() == "same cpp"
    assert host_build_dir.join("autofuse_tiling_data.h").read() == "same header"


def test_replace_host_files_copies_autofuse_cube_tiling_data_when_present(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.mkdir("nested")
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")
    source_dir.join("autofuse_cube_tiling_data.h").write("cube")

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert host_build_dir.join("autofuse_cube_tiling_data.h").read() == "cube"


def test_host_miss_device_hit_keeps_device_replacement_independent(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    device_build_dir = tmpdir.ensure("build", "device", dir=True)
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    replace_root.join("demo_graph_op_kernel.cpp").write("new device kernel")
    device_build_dir.join("demo_graph_op_kernel.cpp").write("old device kernel")

    asc_codegen_compile_module.replace_device_kernel(str(replace_root), str(device_build_dir), "demo_graph")
    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert device_build_dir.join("demo_graph_op_kernel.cpp").read() == "new device kernel"
    assert host_build_dir.listdir() == []


def test_device_miss_host_hit_keeps_host_replacement_independent(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.mkdir("nested")
    device_build_dir = tmpdir.ensure("build", "device", dir=True)
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")
    device_build_dir.join("demo_graph_op_kernel.cpp").write("old device kernel")

    asc_codegen_compile_module.replace_device_kernel(str(replace_root), str(device_build_dir), "demo_graph")
    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert device_build_dir.join("demo_graph_op_kernel.cpp").read() == "old device kernel"
    assert host_build_dir.join("demo_graph_tiling_func_0.cpp").read() == "new0"


def test_host_replacement_happens_once_before_static_shape_compile_and_uses_final_host_dir(monkeypatch,
                                                                                           tmpdir,
                                                                                           asc_codegen_compile_module):
    calls = []

    tmp_path = str(tmpdir)
    host_cv_common_dir = tmpdir.ensure("host", "cv_common", dir=True)

    monkeypatch.setattr(asc_codegen_compile_module,
                        "get_graph_basic_info",
                        lambda params, args: ("demo_graph", 1, 1, True, {}))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "create_compile_dirs",
                        lambda temp_dir: (str(tmpdir.ensure("device", dir=True)), str(tmpdir.ensure("host", dir=True))))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "generate_device_and_host_code",
                        lambda **kwargs: ("kernel", {"k": "v"}))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "is_static_compile",
                        lambda params, tiling_func_srcs: True)
    monkeypatch.setattr(asc_codegen_compile_module,
                        "ascbc_cube_kernel_tiling_pro",
                        lambda *args, **kwargs: kwargs["use_cv_common"].__setitem__(0, True))

    def fake_static_shape_compile(**kwargs):
        if "use_cv_common" in kwargs:
            kwargs["use_cv_common"][0] = True
        calls.append(("static_shape_compile", kwargs["graph_name"]))

    monkeypatch.setattr(asc_codegen_compile_module, "static_shape_compile", fake_static_shape_compile)
    monkeypatch.setattr(asc_codegen_compile_module,
                        "get_replace_kernel_root",
                        lambda: tmpdir.ensure("replace_root", dir=True))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "replace_host_files",
                        lambda root, host_dir, graph_name: calls.append(("replace_host", host_dir, graph_name)))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "replace_kernel",
                        lambda *args, **kwargs: calls.append(("replace_device",)))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "ascbc_kernel_compile",
                        lambda *args, **kwargs: ("kernel.o", "kernel.json"))
    monkeypatch.setattr(asc_codegen_compile_module,
                        "asc_graph_compile_post",
                        lambda *args, **kwargs: calls.append(("post", args[0])))
    monkeypatch.setattr(asc_codegen_compile_module, "timestamp_set", lambda *args, **kwargs: None)

    asc_codegen_compile_module.asc_graph_compile("arg0",
                                                 "kernel_name",
                                                 temp_dir=tmp_path,
                                                 params={
                                                     "schedule_results": object(),
                                                     "vector_core_num": 1,
                                                     "impl_mode": None,
                                                 })

    replace_calls = [item for item in calls if item[0] == "replace_host"]
    assert len(replace_calls) == 1
    assert replace_calls[0][1] == str(host_cv_common_dir)
    order = [item[0] for item in calls]
    assert order.index("replace_host") < order.index("static_shape_compile")


class _LogCapture(object):
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        if args:
            message = message % args
        self.messages.append(message)


def test_replace_host_files_logs_source_target_removed_and_copied(monkeypatch, tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.ensure("nested", dir=True)
    host_build_dir = tmpdir.ensure("build", "host", dir=True)
    log_capture = _LogCapture()

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")
    source_dir.join("autofuse_tiling_data.h").write("tiling")
    host_build_dir.join("demo_graph_tiling_func_old.cpp").write("stale")

    monkeypatch.setattr(asc_codegen_compile_module, "logger", log_capture)

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert any("replace host source dir:" in message for message in log_capture.messages)
    assert any("replace host target dir:" in message for message in log_capture.messages)
    assert any("cleanup stale host tiling files:" in message for message in log_capture.messages)
    assert any("copied host files:" in message for message in log_capture.messages)


def test_find_host_replace_source_dir_error_message_contains_conflict_dirs(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    dir1 = replace_root.mkdir("x")
    dir2 = replace_root.mkdir("y")
    dir1.join("demo_graph_tiling_func_a.cpp").write("a")
    dir2.join("demo_graph_tiling_func_b.cpp").write("b")

    with pytest.raises(RuntimeError) as exc_info:
        asc_codegen_compile_module.find_host_replace_source_dir(str(replace_root), "demo_graph")

    error_message = str(exc_info.value)
    assert str(dir1) in error_message
    assert str(dir2) in error_message


def test_replace_host_files_does_not_touch_infershape_cpp(tmpdir, asc_codegen_compile_module):
    replace_root = tmpdir.mkdir("replace_root")
    source_dir = replace_root.mkdir("nested")
    host_build_dir = tmpdir.ensure("build", "host", dir=True)

    source_dir.join("demo_graph_tiling_func_0.cpp").write("new0")
    source_dir.join("demo_graph_infershape.cpp").write("new infershape")
    host_build_dir.join("demo_graph_infershape.cpp").write("old infershape")

    asc_codegen_compile_module.replace_host_files(str(replace_root), str(host_build_dir), "demo_graph")

    assert host_build_dir.join("demo_graph_tiling_func_0.cpp").read() == "new0"
    assert host_build_dir.join("demo_graph_infershape.cpp").read() == "old infershape"


def test_generate_cmake_lists_contains_stable_solver_link_and_include(tmpdir, asc_codegen_compile_module):
    host_build_dir = tmpdir.ensure("build", "host", dir=True)
    stable_include_dir = "/tmp/stable/include"
    stable_lib = "/tmp/stable/libatt_tiling_solver_stable.a"

    asc_codegen_compile_module.generate_cmake_lists(
        "demo_graph",
        "demo_kernel",
        str(host_build_dir),
        is_last_compile=False,
        is_static_shape=False,
        is_cube=False,
        stable_solver_include_dir=stable_include_dir,
        stable_solver_lib=stable_lib,
    )

    cmake_text = host_build_dir.join("CMakeLists.txt").read()
    assert stable_include_dir in cmake_text
    assert stable_lib in cmake_text


def test_compile_inner_uses_common_src_cache_root_for_stable_version(monkeypatch, tmpdir, compile_adapter_module):
    captured = []
    expected_cache_dir = str(tmpdir.mkdir("kernel_meta_parent"))

    def fake_append(argv, cache_dir, stable_version, stable_solver_files=None, soc_version="Ascend910B", compile_options=""):
        captured.append((cache_dir, stable_version, stable_solver_files, soc_version, compile_options))

    monkeypatch.setattr(compile_adapter_module, "append_stable_solver_args", fake_append)
    monkeypatch.setattr(compile_adapter_module, "get_current_build_config", lambda key: expected_cache_dir, raising=False)

    argv = [
        "--graph_name=demo_graph",
        "--output_file=demo_kernel.so",
        "--soc_version=Ascend910B",
        "--stable_version=stable_v_test",
    ]
    temp_dir = str(tmpdir.mkdir("jit_tmp"))

    compile_adapter_module.compile_inner("tiling_def", "host_tiling", "op_kernel", temp_dir, argv, None)

    assert captured == [(expected_cache_dir, "stable_v_test", None, "Ascend910B", "")]


def test_compile_inner_uses_single_ready_stable_version_when_argv_omits_it(monkeypatch, tmpdir, compile_adapter_module):
    captured = []
    cache_dir = str(tmpdir.mkdir("kernel_meta_parent"))
    stable_version = "stable_solver_v_ready"
    stable_root = compile_adapter_module.get_stable_solver_root(cache_dir, stable_version)
    os.makedirs(stable_root, exist_ok=True)
    compile_adapter_module.mark_stable_solver_ready(cache_dir, stable_version)

    def fake_append(argv, cache_dir_arg, stable_version_arg, stable_solver_files=None, soc_version="Ascend910B", compile_options=""):
        captured.append((cache_dir_arg, stable_version_arg, stable_solver_files, soc_version, compile_options))

    monkeypatch.setattr(compile_adapter_module, "append_stable_solver_args", fake_append)
    monkeypatch.setattr(compile_adapter_module, "get_current_build_config", lambda key: cache_dir, raising=False)

    argv = [
        "--graph_name=demo_graph",
        "--output_file=demo_kernel.so",
        "--soc_version=Ascend910B",
    ]
    temp_dir = str(tmpdir.mkdir("jit_tmp"))

    compile_adapter_module.compile_inner("tiling_def", "host_tiling", "op_kernel", temp_dir, argv, None)

    assert captured == [(cache_dir, stable_version, None, "Ascend910B", "")]


def test_compile_inner_raises_when_multiple_ready_stable_versions_exist(monkeypatch, tmpdir, compile_adapter_module):
    cache_dir = str(tmpdir.mkdir("kernel_meta_parent"))
    for stable_version in ["stable_solver_v_a", "stable_solver_v_b"]:
        stable_root = compile_adapter_module.get_stable_solver_root(cache_dir, stable_version)
        os.makedirs(stable_root, exist_ok=True)
        compile_adapter_module.mark_stable_solver_ready(cache_dir, stable_version)

    monkeypatch.setattr(compile_adapter_module, "get_current_build_config", lambda key: cache_dir, raising=False)

    argv = [
        "--graph_name=demo_graph",
        "--output_file=demo_kernel.so",
        "--soc_version=Ascend910B",
    ]
    temp_dir = str(tmpdir.mkdir("jit_tmp"))

    with pytest.raises(RuntimeError):
        compile_adapter_module.compile_inner("tiling_def", "host_tiling", "op_kernel", temp_dir, argv, None)


def test_pgo_kernel_compile_passes_stable_solver_args_to_host_compile(monkeypatch, tmpdir, asc_codegen_compile_module):
    captured = []

    class _ScheduleResult(object):
        @staticmethod
        def get_input_num():
            return 1

        @staticmethod
        def get_output_num():
            return 1

        @staticmethod
        def get_name():
            return "DemoGraph"

    monkeypatch.setattr(asc_codegen_compile_module, "get_pgo_dir", lambda temp_dir: str(tmpdir.mkdir("pgo")))
    monkeypatch.setattr(asc_codegen_compile_module, "generate_file", lambda *args, **kwargs: None)
    def fake_kernel_compile(*args, **kwargs):
        kernel_path = str(tmpdir.join("kernel.o"))
        json_path = str(tmpdir.join("kernel.json"))
        tmpdir.join("kernel.o").write("obj")
        tmpdir.join("kernel.json").write("{}")
        return kernel_path, json_path

    monkeypatch.setattr(asc_codegen_compile_module, "ascbc_kernel_compile", fake_kernel_compile)

    def fake_host_compile(graph_name, kernel_name, host_build_dir, is_last_compile, is_static_shape,
                          stable_solver_include_dir="", stable_solver_lib=""):
        captured.append((graph_name, kernel_name, stable_solver_include_dir, stable_solver_lib))
        os.makedirs(host_build_dir, exist_ok=True)
        with open(os.path.join(host_build_dir, f"lib{kernel_name}.so"), "w") as file:
            file.write("so")

    monkeypatch.setattr(asc_codegen_compile_module, "ascbc_host_compile", fake_host_compile)

    class _CodeGen(object):
        @staticmethod
        def get_kernel_and_json_generator(*args, **kwargs):
            return "get_kernel_src"

    params = {"schedule_results": _ScheduleResult(), "impl_mode": None}
    result, _ = asc_codegen_compile_module.pgo_kernel_compile(
        "arg0", "demo_kernel", temp_dir=str(tmpdir), params=params, op_kernel_src="kernel",
        code_gen=_CodeGen(), stable_solver_include_dir="/tmp/stable/include",
        stable_solver_lib="/tmp/stable/libatt_tiling_solver_stable.a")

    assert result is True
    assert captured == [("DemoGraph", "demo_kernel", "/tmp/stable/include",
                         "/tmp/stable/libatt_tiling_solver_stable.a")]


def test_asc_graph_compile_passes_stable_solver_args_to_pgo_exec(monkeypatch, tmpdir, asc_codegen_compile_module):
    captured = []

    class _ScheduleResult(object):
        @staticmethod
        def get_input_num():
            return 1

        @staticmethod
        def get_output_num():
            return 1

        @staticmethod
        def is_cube_type():
            return False

        @staticmethod
        def get_cube_attributes():
            return {}

        @staticmethod
        def get_name():
            return "DemoGraph"

    monkeypatch.setattr(asc_codegen_compile_module, "generate_device_and_host_code",
                        lambda **kwargs: ("kernel_src", {"default": "tiling"}, {"tiling_solver_class.h": "x"}))
    monkeypatch.setattr(asc_codegen_compile_module, "get_stable_solver_compile_args",
                        lambda *args, **kwargs: {
                            "stable_solver_include_dir": "/tmp/stable/include",
                            "stable_solver_lib": "/tmp/stable/libatt_tiling_solver_stable.a",
                        })
    monkeypatch.setattr(asc_codegen_compile_module, "is_static_compile", lambda *args, **kwargs: True)
    monkeypatch.setattr(asc_codegen_compile_module, "get_pgo_env_flag", lambda: True)
    monkeypatch.setattr(asc_codegen_compile_module, "get_replace_kernel_root", lambda: None)
    monkeypatch.setattr(asc_codegen_compile_module, "replace_host_files_if_needed", lambda *args, **kwargs: None)
    monkeypatch.setattr(asc_codegen_compile_module, "timestamp_set", lambda *args, **kwargs: None)
    monkeypatch.setattr(asc_codegen_compile_module, "static_shape_compile", lambda *args, **kwargs: None)
    monkeypatch.setattr(asc_codegen_compile_module, "replace_kernel", lambda *args, **kwargs: None)
    monkeypatch.setattr(asc_codegen_compile_module, "ascbc_kernel_compile",
                        lambda *args, **kwargs: (str(tmpdir.join("kernel.o")), str(tmpdir.join("kernel.json"))))
    monkeypatch.setattr(asc_codegen_compile_module, "asc_graph_compile_post", lambda *args, **kwargs: None)
    device_dir = str(tmpdir.ensure("device", dir=True))
    host_dir = str(tmpdir.ensure("host", dir=True))
    monkeypatch.setattr(asc_codegen_compile_module, "get_device_build_dir", lambda *args, **kwargs: device_dir)
    monkeypatch.setattr(asc_codegen_compile_module, "get_host_build_dir", lambda *args, **kwargs: host_dir)

    def fake_pgo_exec(*args, **kwargs):
        captured.append((kwargs["stable_solver_include_dir"], kwargs["stable_solver_lib"]))

    monkeypatch.setattr(asc_codegen_compile_module, "asc_pgo_exec", fake_pgo_exec)

    params = {"schedule_results": _ScheduleResult(), "vector_core_num": "0", "impl_mode": None}
    asc_codegen_compile_module.asc_graph_compile("arg0", "demo_kernel", temp_dir=str(tmpdir), params=params)

    assert captured == [("/tmp/stable/include", "/tmp/stable/libatt_tiling_solver_stable.a")]


@pytest.fixture(scope="module")
def compile_adapter_module():
    _stub_module("asc_op_compile_base")
    _stub_module("asc_op_compile_base.common")
    _stub_module("asc_op_compile_base.common.platform")
    _stub_module("asc_op_compile_base.common.platform.platform_info", get_soc_spec=lambda *args, **kwargs: None)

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


def test_acquire_stable_solver_lock_fails_when_lock_exists(tmpdir, compile_adapter_module):
    cache_dir = str(tmpdir)
    stable_version = "stable_lock_exists_v1"
    first_lock = compile_adapter_module.acquire_stable_solver_lock(cache_dir, stable_version)
    try:
        with pytest.raises(FileExistsError):
            compile_adapter_module.acquire_stable_solver_lock(cache_dir, stable_version)
    finally:
        compile_adapter_module.release_stable_solver_lock(first_lock)



def test_prepare_stable_solver_artifact_builds_archive_and_ready(monkeypatch, tmpdir, compile_adapter_module):
    commands = []

    class _Completed(object):
        returncode = 0

    def fake_run(command, check=True):
        commands.append(command)
        if command[0].endswith("bisheng"):
            output = command[command.index("-o") + 1]
            with open(output, "w") as file:
                file.write("obj")
        elif command[0] == "ar":
            output = command[2]
            with open(output, "w") as file:
                file.write("archive")
        return _Completed()

    monkeypatch.setattr(compile_adapter_module.subprocess, "run", fake_run)

    cache_dir = str(tmpdir)
    stable_version = "stable_verify_v1"
    stable_solver_files = {
        "tiling_solver_types.h": "struct StableSolverInput { int x; };\n",
        "tiling_solver_class.h": "#include \"tiling_solver_types.h\"\nclass StableSolver {};\n",
        "tiling_solver_func.cpp": "#include \"tiling_solver_class.h\"\nint StableSolve() { return 0; }\n",
    }

    compile_adapter_module.prepare_stable_solver_artifact(cache_dir, stable_version, stable_solver_files)

    assert os.path.exists(compile_adapter_module.get_stable_solver_lib(cache_dir, stable_version))
    assert os.path.exists(compile_adapter_module.get_stable_solver_meta_file(cache_dir, stable_version))
    assert os.path.exists(compile_adapter_module.get_stable_solver_ready_flag(cache_dir, stable_version))
    assert not os.path.exists(compile_adapter_module.get_stable_solver_failed_flag(cache_dir, stable_version))
    assert os.path.exists(os.path.join(compile_adapter_module.get_stable_solver_object_dir(cache_dir, stable_version),
                                       "tiling_solver_func.o"))
    assert any(command[0].endswith("bisheng") for command in commands)
    assert any(command[0] == "ar" for command in commands)

    first_command_count = len(commands)
    compile_adapter_module.prepare_stable_solver_artifact(cache_dir, stable_version, stable_solver_files)
    assert len(commands) == first_command_count


def test_prepare_stable_solver_artifact_waits_existing_lock(monkeypatch, tmpdir, compile_adapter_module):
    waited = []
    cache_dir = str(tmpdir)
    stable_version = "stable_wait_v1"
    lock_file = compile_adapter_module.get_stable_solver_lock_file(cache_dir, stable_version)
    os.makedirs(os.path.dirname(lock_file), exist_ok=True)
    with open(lock_file, "w") as file:
        file.write("123\n")

    def fake_wait(cache_dir_arg, stable_version_arg, timeout_sec=30.0, interval_sec=0.1):
        waited.append((cache_dir_arg, stable_version_arg))
        os.remove(lock_file)
        compile_adapter_module.mark_stable_solver_ready(cache_dir_arg, stable_version_arg)

    monkeypatch.setattr(compile_adapter_module, "wait_stable_solver_artifact", fake_wait)
    compile_adapter_module.prepare_stable_solver_artifact(cache_dir, stable_version, None)
    assert waited == [(cache_dir, stable_version)]


def test_compute_stable_solver_version_changes_with_sources_options_and_inputs(compile_adapter_module):
    stable_solver_files = {
        "tiling_solver_types.h": "struct StableSolverInput { int x; };\n",
        "tiling_solver_func.cpp": "int StableSolve() { return 0; }\n",
    }
    generator_sources = {
        "stable_solver_codegen.cpp": "gen stable solver",
    }
    version1 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "", compiler_id="bisheng-1", abi_tag="abi-v1",
        generator_sources=generator_sources)
    version2 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "", compiler_id="bisheng-1", abi_tag="abi-v1",
        generator_sources=generator_sources)
    changed_files = dict(stable_solver_files)
    changed_files["tiling_solver_func.cpp"] = "int StableSolve() { return 1; }\n"
    version3 = compile_adapter_module.compute_stable_solver_version(
        changed_files, "Ascend910B", "", compiler_id="bisheng-1", abi_tag="abi-v1",
        generator_sources=generator_sources)
    version4 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "-O3", compiler_id="bisheng-1", abi_tag="abi-v1",
        generator_sources=generator_sources)
    version5 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "", compiler_id="bisheng-2", abi_tag="abi-v1",
        generator_sources=generator_sources)
    version6 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "", compiler_id="bisheng-1", abi_tag="abi-v2",
        generator_sources=generator_sources)
    version7 = compile_adapter_module.compute_stable_solver_version(
        stable_solver_files, "Ascend910B", "", compiler_id="bisheng-1", abi_tag="abi-v1",
        generator_sources={"stable_solver_codegen.cpp": "changed"})
    assert version1 == version2
    assert version1 != version3
    assert version1 != version4
    assert version1 != version5
    assert version1 != version6
    assert version1 != version7
