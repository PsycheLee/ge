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
pyatc CLI launcher 功能测试 - pytest 框架。

仅验证 ``ge.pyatc`` 与 ``ge._capi.pypyatc_wrapper`` 的 Python 契约：argv
透传、退出码透传、native 加载失败友好提示、ctypes 加载 mode 等；不触发真实
``libpyatc_wrapper.so`` / ATC 编译流程，那些场景由 ST 覆盖。
"""

import ctypes
import importlib
import importlib.util
import os
import sys
import types

import pytest

try:
    from ge.pyatc.__main__ import _build_native_argv, _prepend_current_python_to_path
except ImportError as e:
    pytest.skip(f"无法导入 ge.pyatc 模块: {e}", allow_module_level=True)


@pytest.fixture
def fake_pyatc_lib():
    """构造一个带有可观察 ``GeApiWrapper_Atc_Main`` 的 mock lib 句柄。"""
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

    return _FakeLib()


@pytest.fixture
def stub_pypyatc_wrapper(fake_pyatc_lib):
    """把 ``ge._capi.pypyatc_wrapper`` 替换成只暴露 ``pyatc_lib`` 的 stub。

    避免 ``__main__.main`` 内 ``from ... import pyatc_lib`` 真实触发
    ``ctypes.CDLL("libpyatc_wrapper.so")``。
    """
    module_name = "ge._capi.pypyatc_wrapper"
    saved = sys.modules.get(module_name)
    stub = types.ModuleType(module_name)
    stub.pyatc_lib = fake_pyatc_lib
    sys.modules[module_name] = stub
    try:
        yield fake_pyatc_lib
    finally:
        if saved is not None:
            sys.modules[module_name] = saved
        else:
            sys.modules.pop(module_name, None)


class TestBuildNativeArgv:
    """``_build_native_argv`` 是 argv → ctypes 数组的纯函数转换。"""

    @staticmethod
    def test_argv_passed_through_including_argv0():
        encoded, c_argv = _build_native_argv(["pyatc", "--model=foo.onnx"])

        assert len(c_argv) == 2
        assert c_argv[0] == b"pyatc"
        assert c_argv[1] == b"--model=foo.onnx"
        # encoded 必须是真实 list of bytes（不可被 GC 的 buffer）
        assert encoded == [b"pyatc", b"--model=foo.onnx"]

    @staticmethod
    def test_supports_unicode_arguments():
        encoded, c_argv = _build_native_argv(["pyatc", "--model=模型.onnx"])

        assert c_argv[1] == "--model=模型.onnx".encode("utf-8")
        assert encoded[1] == "--model=模型.onnx".encode("utf-8")

    @staticmethod
    def test_returns_array_with_correct_ctype():
        _, c_argv = _build_native_argv(["pyatc", "--help"])
        # 验证返回的是 ctypes 数组，元素类型为 c_char_p
        assert isinstance(c_argv, ctypes.Array)
        assert c_argv._type_ is ctypes.c_char_p

    @staticmethod
    def test_empty_argv_is_invalid_but_returns_zero_array():
        # 空列表传入会导致 (c_char_p * 0)()，是合法 0 长度数组；ATC native shim
        # 收到 argc=0 会自行返回 1，不在 Python 层做这个校验。
        encoded, c_argv = _build_native_argv([])
        assert len(c_argv) == 0
        assert encoded == []


class TestPrependCurrentPythonToPath:

    @staticmethod
    def test_prepends_python_dir_to_path(monkeypatch):
        monkeypatch.setattr(sys, "executable", "/opt/myenv/bin/python")
        monkeypatch.setenv("PATH", "/usr/bin:/bin")

        _prepend_current_python_to_path()

        assert os.environ["PATH"].startswith("/opt/myenv/bin" + os.pathsep)

    @staticmethod
    def test_prepends_even_when_already_present_but_not_first(monkeypatch):
        monkeypatch.setattr(sys, "executable", "/opt/myenv/bin/python")
        monkeypatch.setenv("PATH", "/usr/bin:/opt/myenv/bin:/bin")

        _prepend_current_python_to_path()

        # 即便 PATH 中已有 /opt/myenv/bin，仍然 prepend 到首位
        assert os.environ["PATH"].split(os.pathsep)[0] == "/opt/myenv/bin"

    @staticmethod
    def test_handles_empty_executable(monkeypatch):
        monkeypatch.setattr(sys, "executable", "")
        monkeypatch.setenv("PATH", "/usr/bin")

        _prepend_current_python_to_path()

        # sys.executable 为空时 dirname 也是空，不应破坏 PATH
        assert os.environ["PATH"] == "/usr/bin"

    @staticmethod
    def test_handles_missing_path_env(monkeypatch):
        monkeypatch.setattr(sys, "executable", "/opt/myenv/bin/python")
        monkeypatch.delenv("PATH", raising=False)

        _prepend_current_python_to_path()

        assert os.environ["PATH"].startswith("/opt/myenv/bin")


class TestMainEntry:
    """覆盖 ``ge.pyatc.__main__.main`` 的关键路径。"""

    @staticmethod
    def test_forwards_sys_argv_to_native_main(monkeypatch, stub_pypyatc_wrapper):
        monkeypatch.setattr(
            sys, "argv", ["/path/to/bin/pyatc", "--model=foo.onnx", "--soc_version=Ascend910"]
        )
        from ge.pyatc.__main__ import main

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

        argc, argv = stub_pypyatc_wrapper.GeApiWrapper_Atc_Main.last_args
        assert argc == 3
        assert argv[0] == b"/path/to/bin/pyatc"
        assert argv[1] == b"--model=foo.onnx"
        assert argv[2] == b"--soc_version=Ascend910"

    @staticmethod
    def test_passes_native_return_code_through(monkeypatch, stub_pypyatc_wrapper):
        monkeypatch.setattr(sys, "argv", ["pyatc", "--help"])
        stub_pypyatc_wrapper.GeApiWrapper_Atc_Main.return_value = 137
        from ge.pyatc.__main__ import main

        with pytest.raises(SystemExit) as exc:
            main()

        assert exc.value.code == 137

    @staticmethod
    def test_oserror_on_native_load_prints_friendly_hint(monkeypatch, capsys):
        # 替换为一个 import 时抛 OSError 的占位模块
        module_name = "ge._capi.pypyatc_wrapper"
        saved = sys.modules.get(module_name)

        class _RaisingLoader:
            def find_spec(self, name, path=None, target=None):
                if name == module_name:
                    return importlib.util.spec_from_loader(name, self)
                return None

            def create_module(self, spec):
                return None

            def exec_module(self, module):
                raise OSError("libpyatc_wrapper.so: cannot open shared object file")

        sys.modules.pop(module_name, None)
        sys.meta_path.insert(0, _RaisingLoader())
        try:
            monkeypatch.setattr(sys, "argv", ["pyatc", "--help"])
            from ge.pyatc.__main__ import main

            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1

            captured = capsys.readouterr()
            assert "pyatc: failed to load native wrapper" in captured.err
            assert "set_env.sh" in captured.err
            assert "libpyatc_wrapper.so" in captured.err
        finally:
            sys.meta_path = [m for m in sys.meta_path if not isinstance(m, _RaisingLoader)]
            if saved is not None:
                sys.modules[module_name] = saved
            else:
                sys.modules.pop(module_name, None)

    @staticmethod
    def test_runtime_error_on_native_load_prints_friendly_hint(monkeypatch, capsys):
        module_name = "ge._capi.pypyatc_wrapper"
        saved = sys.modules.get(module_name)

        class _RaisingLoader:
            def find_spec(self, name, path=None, target=None):
                if name == module_name:
                    return importlib.util.spec_from_loader(name, self)
                return None

            def create_module(self, spec):
                return None

            def exec_module(self, module):
                raise RuntimeError("Failed to load library libpyatc_wrapper.so")

        sys.modules.pop(module_name, None)
        sys.meta_path.insert(0, _RaisingLoader())
        try:
            monkeypatch.setattr(sys, "argv", ["pyatc", "--help"])
            from ge.pyatc.__main__ import main

            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1

            captured = capsys.readouterr()
            assert "pyatc: failed to load native wrapper" in captured.err
            assert "Failed to load library libpyatc_wrapper.so" in captured.err
        finally:
            sys.meta_path = [m for m in sys.meta_path if not isinstance(m, _RaisingLoader)]
            if saved is not None:
                sys.modules[module_name] = saved
            else:
                sys.modules.pop(module_name, None)

    @staticmethod
    def test_path_prepended_before_native_load(monkeypatch, stub_pypyatc_wrapper):
        monkeypatch.setattr(sys, "executable", "/opt/myenv/bin/python")
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setattr(sys, "argv", ["pyatc", "--help"])
        from ge.pyatc.__main__ import main

        with pytest.raises(SystemExit):
            main()

        assert os.environ["PATH"].startswith("/opt/myenv/bin" + os.pathsep)


class TestPypyatcWrapperLoad:
    """验证 ``ge._capi.pypyatc_wrapper`` 模块加载契约。"""

    @staticmethod
    def test_uses_rtld_global_now(monkeypatch):
        """模块加载时必须以 ``RTLD_GLOBAL | RTLD_NOW`` 调用 ``load_lib_from_path``。"""
        captured = {}

        class _FakeFunc:
            argtypes = None
            restype = None

        class _FakeLib:
            GeApiWrapper_Atc_Main = _FakeFunc()

        def _fake_load_lib_from_path(name, directory, mode=None):
            captured["name"] = name
            captured["mode"] = mode
            return _FakeLib()

        from ge._capi import _lib_loader as lib_loader_mod

        monkeypatch.setattr(lib_loader_mod, "load_lib_from_path", _fake_load_lib_from_path)
        # 确保从干净状态重新加载 pypyatc_wrapper
        sys.modules.pop("ge._capi.pypyatc_wrapper", None)
        try:
            import ge._capi.pypyatc_wrapper as wrapper_mod  # noqa: F401
        finally:
            sys.modules.pop("ge._capi.pypyatc_wrapper", None)

        assert captured["name"] == "libpyatc_wrapper.so"
        expected = getattr(os, "RTLD_GLOBAL", 0) | getattr(os, "RTLD_NOW", 0)
        assert captured["mode"] == expected

    @staticmethod
    def test_argtypes_and_restype_configured(monkeypatch):
        class _FakeFunc:
            argtypes = None
            restype = None

        class _FakeLib:
            GeApiWrapper_Atc_Main = _FakeFunc()

        fake_lib = _FakeLib()

        def _fake_load_lib_from_path(name, directory, mode=None):
            return fake_lib

        from ge._capi import _lib_loader as lib_loader_mod

        monkeypatch.setattr(lib_loader_mod, "load_lib_from_path", _fake_load_lib_from_path)
        sys.modules.pop("ge._capi.pypyatc_wrapper", None)
        try:
            import ge._capi.pypyatc_wrapper  # noqa: F401
        finally:
            sys.modules.pop("ge._capi.pypyatc_wrapper", None)

        assert fake_lib.GeApiWrapper_Atc_Main.argtypes == [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        assert fake_lib.GeApiWrapper_Atc_Main.restype is ctypes.c_int
