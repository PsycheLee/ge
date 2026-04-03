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

"""Unit tests for the Python pass bootstrap layer."""

import importlib
import os
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

bridge = importlib.import_module("ge.pass._bridge")
bootstrap = importlib.import_module("ge.pass.bootstrap")
passes = importlib.import_module("ge.passes")


def _write_python_pass_module(dir_path: Path, module_name: str, pass_name: str) -> Path:
    file_path = dir_path / f"{module_name}.py"
    file_path.write_text(textwrap.dedent(f"""
        from ge.passes import FusionBasePass, PassStage, register_fusion_pass

        @register_fusion_pass(name="{pass_name}", stage=PassStage.AFTER_INFER_SHAPE)
        class {pass_name}(FusionBasePass):
            def __init__(self):
                self.counter = 0

            def run(self, graph, context):
                self.counter += 1
                return {{
                    "graph": graph,
                    "context_pass_name": context.pass_name,
                    "counter": self.counter,
                }}
    """).strip() + "\n", encoding="utf-8")
    return file_path


class _FakeEntryPoint:
    def __init__(self, name: str, module):
        self.name = name
        self._module = module

    def load(self):
        return self._module


class TestPassBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        passes.clear_registered_passes()
        bridge.clear_pass_holders()

    def tearDown(self) -> None:
        bridge.clear_pass_holders()
        passes.clear_registered_passes()

    def test_load_pass_plugins_from_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = _write_python_pass_module(Path(tmpdir), "path_pass", "PathPass")
            modules = bootstrap.load_pass_plugins(py_pass_path=str(module_path))
            self.assertEqual(len(modules), 1)
            registered = passes.get_registered_passes()
            self.assertEqual(len(registered), 1)
            self.assertEqual(registered[0].pass_name, "PathPass")

    def test_load_pass_plugins_from_module(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir)
            _write_python_pass_module(temp_path, "module_pass", "ModulePass")
            sys.path.insert(0, tmpdir)
            try:
                modules = bootstrap.load_pass_plugins(py_pass_module="module_pass")
                self.assertEqual(len(modules), 1)
                self.assertEqual(passes.get_registered_passes()[0].pass_name, "ModulePass")
            finally:
                sys.path.remove(tmpdir)
                sys.modules.pop("module_pass", None)

    def test_load_pass_plugins_from_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = _write_python_pass_module(Path(tmpdir), "env_pass", "EnvPass")
            with mock.patch.dict(os.environ, {bootstrap.ENV_PY_PASS_PATH: str(module_path)}):
                modules = bootstrap.load_pass_plugins()
            self.assertEqual(len(modules), 1)
            self.assertEqual(passes.get_registered_passes()[0].pass_name, "EnvPass")

    def test_load_pass_plugins_from_entry_points(self):
        module = types.ModuleType("entry_point_pass_module")
        exec(textwrap.dedent("""
            from ge.passes import FusionBasePass, PassStage, register_fusion_pass

            @register_fusion_pass(name="EntryPointPass", stage=PassStage.AFTER_INFER_SHAPE)
            class EntryPointPass(FusionBasePass):
                def run(self, graph, context):
                    return "ok"
        """), module.__dict__)
        with mock.patch.object(bootstrap, "_iter_plugin_entry_points",
                               return_value=[_FakeEntryPoint("entry_pass", module)]):
            modules = bootstrap.load_pass_plugins()
        self.assertEqual(len(modules), 1)
        self.assertEqual(passes.get_registered_passes()[0].pass_name, "EntryPointPass")

    def test_bridge_create_run_destroy_holder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            module_path = _write_python_pass_module(Path(tmpdir), "bridge_pass", "BridgePass")
            descriptors = bridge.load_and_get_pass_descriptors(py_pass_path=str(module_path))
            self.assertEqual(len(descriptors), 1)
            descriptor_key = descriptors[0]["descriptor_key"]
            first_instance_id = "BridgePass#1"
            second_instance_id = "BridgePass#2"
            self.assertTrue(bridge.create_pass_holder(first_instance_id, descriptor_key))
            self.assertTrue(bridge.create_pass_holder(second_instance_id, descriptor_key))
            first = bridge.run_fusion_base_pass(first_instance_id, graph={"name": "g1"},
                                                context={"pass_name": "BridgePass"})
            first_again = bridge.run_fusion_base_pass(first_instance_id, graph={"name": "g1"},
                                                      context={"pass_name": "BridgePass"})
            second = bridge.run_fusion_base_pass(second_instance_id, graph={"name": "g2"},
                                                 context={"pass_name": "BridgePass"})
            self.assertEqual(first["counter"], 1)
            self.assertEqual(first_again["counter"], 2)
            self.assertEqual(second["counter"], 1)
            self.assertEqual(second["context_pass_name"], "BridgePass")
            self.assertTrue(bridge.destroy_pass_holder(first_instance_id))
            self.assertTrue(bridge.destroy_pass_holder(second_instance_id))


if __name__ == "__main__":
    unittest.main()
