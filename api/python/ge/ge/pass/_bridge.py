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

"""Bridge-facing Python runtime helpers for GE passes."""

import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .base import PassContext
from .bootstrap import get_registered_passes, load_pass_plugins
from .registry import get_registered_pass_by_holder_key


@dataclass
class _PassHolder:
    holder_key: str
    instance: Any


_HOLDER_LOCK = threading.RLock()
_PASS_HOLDERS: Dict[str, _PassHolder] = {}


def load_and_get_pass_descriptors(py_pass_path: Optional[Any] = None,
                                  py_pass_module: Optional[Any] = None) -> list:
    load_pass_plugins(py_pass_path=py_pass_path, py_pass_module=py_pass_module)
    return get_registered_passes()


def create_pass_holder(holder_key: str) -> bool:
    descriptor = get_registered_pass_by_holder_key(holder_key)
    if descriptor is None:
        raise KeyError(f"python pass holder_key not found: {holder_key}")
    with _HOLDER_LOCK:
        if holder_key in _PASS_HOLDERS:
            return True
        _PASS_HOLDERS[holder_key] = _PassHolder(holder_key=holder_key, instance=descriptor.cls())
    return True


def destroy_pass_holder(holder_key: str) -> bool:
    with _HOLDER_LOCK:
        return _PASS_HOLDERS.pop(holder_key, None) is not None


def run_fusion_base_pass(holder_key: str, graph: Any, context: Optional[Any] = None) -> Any:
    with _HOLDER_LOCK:
        holder = _PASS_HOLDERS.get(holder_key)
    if holder is None:
        raise KeyError(f"python pass holder is not created: {holder_key}")
    if isinstance(context, PassContext):
        pass_context = context
    elif isinstance(context, dict):
        pass_context = PassContext(
            pass_name=str(context.get("pass_name", "")),
            options=dict(context.get("options", {})),
        )
    else:
        pass_context = PassContext()
    return holder.instance.run(graph, pass_context)


def clear_pass_holders() -> None:
    with _HOLDER_LOCK:
        _PASS_HOLDERS.clear()
