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
COMPILE_ADAPTER_PATH = os.path.join(PYTHON_DIR, "compile_adapter.py")
ASCENDC_COMPILE_PATH = os.path.join(PYTHON_DIR, "ascendc_compile.py")


class _SimpleNamespace(object):
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


@pytest.fixture
def compile_adapter_module(monkeypatch):
    ascendc_compile_stub = _stub_module(
        "autofuse.ascendc_compile",
        main=lambda *args, **kwargs: None,
        str2bool=lambda value: value.lower() in ("true", "1", "yes", "y"),
    )
    package = _stub_module("autofuse")
    package.ascendc_compile = ascendc_compile_stub

    spec = importlib.util.spec_from_file_location("autofuse.compile_adapter", COMPILE_ADAPTER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ascendc_compile_module(monkeypatch):
    _stub_module("asc_op_compile_base")
    _stub_module("asc_op_compile_base.common")
    _stub_module("asc_op_compile_base.common.platform")
    _stub_module("asc_op_compile_base.common.platform.platform_info", get_soc_spec=lambda *args, **kwargs: 0)

    package = _stub_module("autofuse")
    spec = importlib.util.spec_from_file_location("autofuse.ascendc_compile", ASCENDC_COMPILE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    package.ascendc_compile = module
    return module


def test_compile_inner_writes_pgo_source_when_spike_enabled(tmpdir, monkeypatch, compile_adapter_module):
    captured = {}

    def fake_main(argv, temp_dir, use_spike=False, pgo_src=None):
        captured["argv"] = list(argv)
        captured["temp_dir"] = temp_dir
        captured["use_spike"] = use_spike
        captured["pgo_src"] = pgo_src

    monkeypatch.setattr(compile_adapter_module.ascendc_compile, "main", fake_main)

    work_dir = str(tmpdir.mkdir("work"))
    argv = ["--graph_name", "DemoGraph", "--output_file", "/tmp/libdemo.so"]
    pgo_src = "int main() { return 0; }\n"

    compile_adapter_module.compile_inner(
        "tiling-data",
        "host-code",
        "device-code",
        work_dir,
        list(argv),
        use_spike=True,
        pgo_src=pgo_src,
    )

    assert tmpdir.join("work", "host", "demo_graph_pgo.cpp").read() == pgo_src
    assert captured["use_spike"] is True
    assert captured["pgo_src"] == pgo_src


def test_main_copies_initial_so_to_pgo_dir_for_spike(tmpdir, monkeypatch, ascendc_compile_module):
    temp_dir = str(tmpdir.mkdir("temp").mkdir("build"))
    output_dir = tmpdir.mkdir("out")
    output_file = os.path.join(str(output_dir), "libdemo.so")
    args = _SimpleNamespace(
        lib_type="SHARED",
        output_file=output_file,
        graph_name="demo_graph",
        force_unknown=False,
        config_file="",
        host_files="demo_host.cpp",
        device_files="demo_device.cpp",
    )

    monkeypatch.setattr(ascendc_compile_module, "parse_compile_args", lambda argv: args)
    monkeypatch.setattr(ascendc_compile_module, "maybe_generate_spike_config", lambda **kwargs: None)
    monkeypatch.setattr(ascendc_compile_module, "static_shape_compile", lambda *args, **kwargs: None)

    def fake_compile_autofuse_target(local_args, local_temp_dir):
        so_path = os.path.join(local_temp_dir, os.path.basename(local_args.output_file))
        with open(so_path, "w") as file:
            file.write("so-data")

    monkeypatch.setattr(ascendc_compile_module, "compile_autofuse_target", fake_compile_autofuse_target)

    result = ascendc_compile_module.main([], temp_dir, use_spike=True, pgo_src="int main() { return 0; }\n")

    pgo_so = os.path.abspath(os.path.join(temp_dir, "..", "..", "pgo", "libdemo_graph.so"))
    assert result is True
    assert os.path.exists(pgo_so)
    with open(pgo_so, "r") as file:
        assert file.read() == "so-data"
