#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
pyatc CLI launcher 功能测试 - pytest 框架
"""

import ctypes
import importlib
import os
import sys
import types

import pytest

try:
    import ge.pyatc.__main__ as pyatc_main
except ImportError as e:
    pytest.skip(f"无法导入 ge.pyatc 模块: {e}", allow_module_level=True)


class _FakeFunc:
    def __init__(self):
        self.argtypes = None
        self.restype = None
        self.last_args = None
        self.return_value = 0

    def __call__(self, argc, argv):
        self.last_args = (argc, argv)
        return self.return_value


class _FakeLib:
    def __init__(self):
        self.GeApiWrapper_Atc_Main = _FakeFunc()


@pytest.fixture
def fake_pyatc_lib():
    return _FakeLib()


# @pytest.fixture
# def pyatc_main(monkeypatch, fake_pyatc_lib):
#     wrapper_name = "ge._capi.pypyatc_wrapper"
#     main_name = "ge.pyatc.__main__"
#     stub = types.ModuleType(wrapper_name)
#     stub.pyatc_lib = fake_pyatc_lib
#     monkeypatch.setitem(sys.modules, wrapper_name, stub)
#     sys.modules.pop(main_name, None)
#     try:
#         yield importlib.import_module(main_name)
#     except ImportError as e:
#         pytest.skip(f"无法导入 ge.pyatc 模块: {e}")
#     finally:
#         sys.modules.pop(main_name, None)


class TestPyAtc:
    @staticmethod
    def test_argv_passed_through_including_argv0():
        encoded, c_argv = pyatc_main._build_native_argv(["pyatc", "--model=foo.onnx"])

        assert len(c_argv) == 2
        assert c_argv[0] == b"pyatc"
        assert c_argv[1] == b"--model=foo.onnx"
        # encoded 必须是真实 list of bytes（不可被 GC 的 buffer）
        assert encoded == [b"pyatc", b"--model=foo.onnx"]

    @staticmethod
    def test_supports_unicode_arguments():
        encoded, c_argv = pyatc_main._build_native_argv(["pyatc", "--model=模型.onnx"])

        assert c_argv[1] == "--model=模型.onnx".encode("utf-8")
        assert encoded[1] == "--model=模型.onnx".encode("utf-8")

    @staticmethod
    def test_returns_array_with_correct_ctype():
        _, c_argv = pyatc_main._build_native_argv(["pyatc", "--help"])
        # 验证返回的是 ctypes 数组，元素类型为 c_char_p
        assert isinstance(c_argv, ctypes.Array)
        assert c_argv._type_ is ctypes.c_char_p

    @staticmethod
    def test_forwards_sys_argv_to_native_main(monkeypatch, fake_pyatc_lib):
        monkeypatch.delenv("GE_PYATC_CMDLINE_ARGV0", raising=False)
        monkeypatch.setattr(pyatc_main, "pyatc_lib", fake_pyatc_lib)
        monkeypatch.setattr(
            sys, "argv", ["/path/to/bin/pyatc", "--model=foo.onnx", "--soc_version=Ascend910"]
        )

        with pytest.raises(SystemExit) as exc:
            pyatc_main.main()
        assert exc.value.code == 0

        argc, argv = fake_pyatc_lib.GeApiWrapper_Atc_Main.last_args
        assert argc == 3
        assert argv[0] == b"/path/to/bin/pyatc"
        assert argv[1] == b"--model=foo.onnx"
        assert argv[2] == b"--soc_version=Ascend910"

    @staticmethod
    def test_uses_cmdline_argv0_from_env(monkeypatch, fake_pyatc_lib):
        monkeypatch.setenv("GE_PYATC_CMDLINE_ARGV0", "/real/cann/bin/pyatc")
        monkeypatch.setattr(pyatc_main, "pyatc_lib", fake_pyatc_lib)
        monkeypatch.setattr(sys, "argv", ["/tmp/pyatc", "--help"])

        with pytest.raises(SystemExit) as exc:
            pyatc_main.main()

        assert exc.value.code == 0
        argc, argv = fake_pyatc_lib.GeApiWrapper_Atc_Main.last_args
        assert argc == 2
        assert argv[0] == b"/real/cann/bin/pyatc"
        assert argv[1] == b"--help"

    @staticmethod
    def test_python_module_entry_sets_usage_name_and_cmdline_argv0(monkeypatch, fake_pyatc_lib):
        monkeypatch.delenv("GE_PYATC_PROGRAM_NAME", raising=False)
        monkeypatch.delenv("GE_PYATC_CMDLINE_ARGV0", raising=False)
        monkeypatch.setattr(pyatc_main, "pyatc_lib", fake_pyatc_lib)
        monkeypatch.setattr(sys, "executable", "/opt/myenv/bin/python")
        monkeypatch.setattr(sys, "argv", ["/pkg/ge/pyatc/__main__.py", "--help"])

        with pytest.raises(SystemExit) as exc:
            pyatc_main.main()

        assert exc.value.code == 0
        assert os.environ["GE_PYATC_PROGRAM_NAME"] == "python -m ge.pyatc"
        argc, argv = fake_pyatc_lib.GeApiWrapper_Atc_Main.last_args
        assert argc == 2
        assert argv[0] == b"/opt/myenv/bin/python -m ge.pyatc"
        assert argv[1] == b"--help"

    @staticmethod
    def test_existing_usage_program_name_is_not_overwritten(monkeypatch):
        monkeypatch.setenv("GE_PYATC_PROGRAM_NAME", "pyatc")

        pyatc_main._set_usage_program_name("/pkg/ge/pyatc/__main__.py")

        assert os.environ["GE_PYATC_PROGRAM_NAME"] == "pyatc"
