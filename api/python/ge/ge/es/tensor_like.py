#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

"""Handling tensor-like operands in eager-style graph construction."""

from __future__ import annotations

from typing import Any, List, Tuple, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from ge.es import GraphBuilder, TensorHolder

Number = Union[int, float]
TensorLike = Union[Number, List['TensorLike']]


def convert_to_tensor_holder(value: Union['TensorHolder', 'TensorLike'],
                             owner_builder: 'GraphBuilder') -> 'TensorHolder':
    """
    Convert value to TensorHolder object.
    Args:
        value: TensorHolder or int|float or nested lists of int|float
        owner_builder: The GraphBuilder that owns this value.
    Returns:
        TensorHolder object
    Raises:
        TypeError: If value is not TensorHolder or TensorLike.
    """
    from ge.es.tensor_holder import TensorHolder
    if not value or isinstance(value, TensorHolder):
        return value
    if isinstance(value, (int, float)):
        return _convert_scalar_to_tensor_holder(value, owner_builder)

    if isinstance(value, list):
        return _convert_list_to_tensor_holder(value, owner_builder)

    raise TypeError("Value must be TensorHolder or int|float or nested lists of int|float")


def resolve_builder(*values: Union['TensorLike', 'TensorHolder']) -> 'GraphBuilder':
    """
    Resolve the owning GraphBuilder from inputs.

    Args:
        *values: TensorHolder or TensorLike arguments.

    Returns:
        The owner GraphBuilder.

    Raises:
        ValueError: If no TensorHolder is provided to infer the GraphBuilder.
    """
    if not values:
        raise ValueError("At least one argument is required to resolve GraphBuilder")

    from ge.es.tensor_holder import TensorHolder
    for value in values:
        if isinstance(value, TensorHolder):
            return value.get_owner_builder()

    raise ValueError("At least one TensorHolder argument is required")


def _flatten_and_infer_shape(value: List['TensorLike']) -> Tuple[List['Number'], List[int]]:
    """
    Flatten nested numeric lists and infer their tensor shape.

    Args:
        value: List whose leaves are ints/floats.

    Returns:
        A pair of (flat_values, shape) (e.g., [[1, 2], [3, 4]] -> ([1, 2, 3, 4], [2, 2])).

    Raises:
        TypeError: value or any nested element is neither list nor numeric.
        ValueError: Nested shapes differ.
    """
    if not value:
        return value, [0]

    def _recurse(current: 'TensorLike') -> Tuple[List['Number'], List[int]]:
        if isinstance(current, (int, float)):
            return [current], []

        if not isinstance(current, list) or not current:
            raise TypeError("Value must be int|float or nested lists of int|float")

        first_flat, inner_shape = _recurse(current[0])
        flat_acc: List[Number] = list(first_flat)

        for elem in current[1:]:
            sub_flat, sub_shape = _recurse(elem)
            if sub_shape != inner_shape:
                raise ValueError("Irregular nested list: all sub-lists must have the same shape")
            flat_acc.extend(sub_flat)

        return flat_acc, [len(current)] + inner_shape

    return _recurse(value)


def _convert_scalar_to_tensor_holder(value: 'Number', owner_builder: 'GraphBuilder') -> 'TensorHolder':
    """
    Convert scalar to TensorHolder object.

    Args:
        value: int or float scaler
        owner_builder: The GraphBuilder that owns this value.

    Returns:
        TensorHolder representing the scalar.

    Raises:
        TypeError: If value is not a number.
    """
    if isinstance(value, int):
        return owner_builder.create_scalar_int64(value)

    if isinstance(value, float):
        return owner_builder.create_scalar_float(value)

    raise TypeError("Value must be a number")


def _convert_list_to_tensor_holder(value: List[Any], owner_builder: 'GraphBuilder') -> 'TensorHolder':
    """
    Convert list to TensorHolder object.

    Args:
        value: nested lists of int/float
        owner_builder: The GraphBuilder that owns this value.

    Returns:
        TensorHolder representing the list.
    """
    flat_values, shape = _flatten_and_infer_shape(value)
    has_float = any(isinstance(v, float) for v in flat_values)
    if has_float:
        return owner_builder.create_const_float(flat_values, shape=shape)
    return owner_builder.create_const_int64(flat_values, shape=shape)
