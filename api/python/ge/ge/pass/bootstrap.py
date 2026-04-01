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

"""Discovery and loading utilities for Python GE pass plugins."""

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, List, Optional, Sequence

from .registry import get_registered_pass_dicts

try:
    from importlib.metadata import entry_points
except ImportError:
    from importlib_metadata import entry_points  # type: ignore


ENTRY_POINT_GROUP = "ge.pass.plugins"
ENV_PY_PASS_PATH = "ASCEND_GE_PY_PASS_PATH"


def _iter_plugin_entry_points() -> List[Any]:
    try:
        candidates = entry_points(group=ENTRY_POINT_GROUP)
        if isinstance(candidates, dict):
            return list(candidates.get(ENTRY_POINT_GROUP, []))
        return list(candidates)
    except TypeError:
        candidates = entry_points()
        if hasattr(candidates, "select"):
            return list(candidates.select(group=ENTRY_POINT_GROUP))
        return list(candidates.get(ENTRY_POINT_GROUP, []))


def _coerce_to_module(obj: Any, plugin_name: str) -> ModuleType:
    if isinstance(obj, ModuleType):
        return obj
    if isinstance(obj, str):
        return importlib.import_module(obj)
    if callable(obj):
        return _coerce_to_module(obj(), plugin_name)
    raise TypeError(f"Plugin '{plugin_name}' returned unexpected type: {type(obj).__name__}")


def _normalize_csv_or_list(values: Optional[Any]) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [item.strip() for item in values.split(",") if item.strip()]
    if isinstance(values, (list, tuple, set)):
        return [str(item).strip() for item in values if str(item).strip()]
    raise TypeError(f"unsupported plugin source value: {type(values).__name__}")


def _normalize_path_list(py_pass_path: Optional[Any]) -> List[str]:
    if py_pass_path is None:
        return []
    if isinstance(py_pass_path, str):
        return [item.strip() for item in py_pass_path.split(os.pathsep) if item.strip()]
    if isinstance(py_pass_path, (list, tuple, set)):
        return [str(item).strip() for item in py_pass_path if str(item).strip()]
    raise TypeError(f"unsupported py_pass_path value: {type(py_pass_path).__name__}")


def _load_module_from_file(file_path: Path) -> ModuleType:
    module_name = f"_ge_py_pass_{file_path.stem}_{abs(hash(str(file_path)))}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load python pass file: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _scan_modules_from_path(path_item: str) -> List[ModuleType]:
    path = Path(path_item)
    if not path.exists():
        raise FileNotFoundError(f"python pass path does not exist: {path}")
    if path.is_file():
        if path.suffix != ".py":
            raise ValueError(f"python pass file must end with .py: {path}")
        return [_load_module_from_file(path)]

    modules: List[ModuleType] = []
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        if child.name.startswith("_"):
            continue
        if child.is_file() and child.suffix == ".py":
            modules.append(_load_module_from_file(child))
            continue
        if child.is_dir() and (child / "__init__.py").exists():
            modules.append(importlib.import_module(child.name))
    return modules


def _load_modules_by_name(module_names: Sequence[str]) -> List[ModuleType]:
    return [importlib.import_module(module_name) for module_name in module_names]


def _load_modules_from_entry_points() -> List[ModuleType]:
    modules: List[ModuleType] = []
    for entry_point in _iter_plugin_entry_points():
        modules.append(_coerce_to_module(entry_point.load(), getattr(entry_point, "name", "unknown")))
    return modules


def load_pass_plugins(py_pass_path: Optional[Any] = None, py_pass_module: Optional[Any] = None) -> List[ModuleType]:
    """Load pass plugins in the agreed priority order."""

    loaded_modules: List[ModuleType] = []
    seen_module_names = set()

    def append_modules(modules: Iterable[ModuleType]) -> None:
        for module in modules:
            module_name = getattr(module, "__name__", "")
            if module_name in seen_module_names:
                continue
            seen_module_names.add(module_name)
            loaded_modules.append(module)

    normalized_paths = _normalize_path_list(py_pass_path)
    normalized_modules = _normalize_csv_or_list(py_pass_module)

    for path_item in normalized_paths:
        append_modules(_scan_modules_from_path(path_item))
    append_modules(_load_modules_by_name(normalized_modules))
    append_modules(_load_modules_from_entry_points())

    env_paths = []
    if not normalized_paths and not normalized_modules:
        env_paths = _normalize_path_list(os.getenv(ENV_PY_PASS_PATH))
    for path_item in env_paths:
        append_modules(_scan_modules_from_path(path_item))
    return loaded_modules


def get_registered_passes() -> List[dict]:
    return get_registered_pass_dicts()
