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

"""TensorHolder module for tensor operations in eager-style graph construction."""

import ctypes
from typing import List, Optional
from ge._capi.pyes_graph_builder_wrapper import (
    esb_lib,
    EsCTensorHolderPtr,
    is_generated_lib_available,
    get_generated_lib,
    c_int64,
    GENERATED_LIB_NAME
)

from ge.graph.types import DataType, Format


class TensorHolder:
    """TensorHolder for tensor operations in eager-style graph construction.
    
    This class provides a Pythonic interface for tensor operations using
    the eager-style graph builder C API.
    
    Example:
        >>> builder = GraphBuilder("my_graph")
        >>> tensor1 = builder.create_const_float(1.0)
        >>> tensor2 = builder.create_const_float(2.0)
        >>> result = tensor1 + tensor2  # Uses operator overloading
        >>> result = Add(tensor1, tensor2)  # Or explicit method call
    """

    def __init__(self):
        """Prevent direct instantiation of TensorHolder objects."""
        raise RuntimeError("TensorHolder objects should not be created directly")

    @classmethod
    def _create_from(cls, handle: EsCTensorHolderPtr) -> 'TensorHolder':
        """Create TensorHolder object from C++ pointer. (internal use only by e.g GraphBuilder.create_input(),
         do not use this method directly)

        Args:
            handle: C++ EsCTensorHolder object pointer.

        Returns:
            TensorHolder object.

        Raises:
            ValueError: If handle is None.
        """
        if not handle:
            raise ValueError("Tensor handle cannot be None")
        instance = cls.__new__(cls)
        instance._handle = handle
        return instance

    def set_data_type(self, data_type: DataType) -> None:
        """Set tensor data type.
        
        Args:
            data_type: Data type using DataType enum.
            
        Raises:
            TypeError: If data_type is not a DataType enum.
        """
        if not isinstance(data_type, DataType):
            raise TypeError("Data type must be a DataType enum")

        if esb_lib.EsSetDataType(self._handle, ctypes.c_int(data_type.value)) != 0:
            raise RuntimeError(f"Failed to set data type")

    def set_format(self, format: Format) -> None:
        """Set tensor data format.
        
        Args:
            format: Data format using Format enum.
            
        Raises:
            TypeError: If format is not a Format enum.
        """
        if not isinstance(format, Format):
            raise TypeError("Format must be a Format enum")

        if esb_lib.EsSetFormat(self._handle, ctypes.c_int(format.value)) != 0:
            raise RuntimeError(f"Failed to set format")

    def set_shape(self, shape: List[int]) -> None:
        """Set tensor shape.
        
        Args:
            shape: List of shape dimensions.
            
        Raises:
            TypeError: If shape is not a list of integers.
        """
        if not isinstance(shape, list):
            raise TypeError("Shape must be a list of integers")

        if not all(isinstance(dim, int) for dim in shape):
            raise TypeError("All shape dimensions must be integers")

        dim_num = len(shape)
        shape_array = (c_int64 * dim_num)(*shape)
        if esb_lib.EsSetShape(self._handle, shape_array, c_int64(dim_num)) != 0:
            raise RuntimeError(f"Failed to set shape")

    def _check_generated_lib(self) -> None:
        """Check if generated operator library is available.
        
        Raises:
            RuntimeError: If generated library is not available.
        """
        if not is_generated_lib_available():
            raise RuntimeError(
                f"Operation not available: {GENERATED_LIB_NAME} is not found or failed to load. "
                "This library contains the generated operator functions (EsAdd, EsSub, EsMul, EsDiv). "
                "Please ensure the library is built and available in the library path."
            )

    # ttodo:后续支持传入数值，比如tensor1 + 1.0
    def add(self, other: 'TensorHolder') -> 'TensorHolder':
        """Add two tensors.
        
        Args:
            other: Another TensorHolder object.
            
        Returns:
            New TensorHolder representing the result.
            
        Raises:
            TypeError: If other is not a TensorHolder.
            RuntimeError: If operation fails or library is not available.
        """
        if not isinstance(other, TensorHolder):
            raise TypeError("Operand must be a TensorHolder")

        self._check_generated_lib()
        generated_lib = get_generated_lib()

        result_handle = generated_lib.EsAdd(self._handle, other._handle)
        if not result_handle:
            raise RuntimeError("Failed to create add operation")
        return TensorHolder._create_from(result_handle)

    def sub(self, other: 'TensorHolder') -> 'TensorHolder':
        """Subtract two tensors.
        
        Args:
            other: Another TensorHolder object.
            
        Returns:
            New TensorHolder representing the result.
            
        Raises:
            TypeError: If other is not a TensorHolder.
            RuntimeError: If operation fails or library is not available.
        """
        if not isinstance(other, TensorHolder):
            raise TypeError("Operand must be a TensorHolder")

        self._check_generated_lib()
        generated_lib = get_generated_lib()

        result_handle = generated_lib.EsSub(self._handle, other._handle)
        if not result_handle:
            raise RuntimeError("Failed to create sub operation")
        return TensorHolder._create_from(result_handle)

    def mul(self, other: 'TensorHolder') -> 'TensorHolder':
        """Multiply two tensors.
        
        Args:
            other: Another TensorHolder object.
            
        Returns:
            New TensorHolder representing the result.
            
        Raises:
            TypeError: If other is not a TensorHolder.
            RuntimeError: If operation fails or library is not available.
        """
        if not isinstance(other, TensorHolder):
            raise TypeError("Operand must be a TensorHolder")

        self._check_generated_lib()
        generated_lib = get_generated_lib()

        result_handle = generated_lib.EsMul(self._handle, other._handle)
        if not result_handle:
            raise RuntimeError("Failed to create mul operation")
        return TensorHolder._create_from(result_handle)

    def div(self, other: 'TensorHolder') -> 'TensorHolder':
        """Divide two tensors.
        
        Args:
            other: Another TensorHolder object.
            
        Returns:
            New TensorHolder representing the result.
            
        Raises:
            TypeError: If other is not a TensorHolder.
            RuntimeError: If operation fails or library is not available.
        """
        if not isinstance(other, TensorHolder):
            raise TypeError("Operand must be a TensorHolder")

        self._check_generated_lib()
        generated_lib = get_generated_lib()

        result_handle = generated_lib.EsDiv(self._handle, other._handle)
        if not result_handle:
            raise RuntimeError("Failed to create div operation")
        return TensorHolder._create_from(result_handle)

    # Operator overloading support
    def __add__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support + operator."""
        return self.add(other)

    def __sub__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support - operator."""
        return self.sub(other)

    def __mul__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support * operator."""
        return self.mul(other)

    def __truediv__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support / operator."""
        return self.div(other)

    def __radd__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support right addition operator."""
        return self.add(other)

    def __rsub__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support right subtraction operator."""
        return other.sub(self)

    def __rmul__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support right multiplication operator."""
        return self.mul(other)

    def __rtruediv__(self, other: 'TensorHolder') -> 'TensorHolder':
        """Support right division operator."""
        return other.div(self)

    def _get_producer(self) -> 'Node':
        """Get the producer node of this tensor. (internal use by internal api)
        
        Returns:
            Node object representing the producer node.
            The returned Node object is a snapshot and does not own the underlying pointer.
            
        Raises:
            RuntimeError: If getting producer fails.
        """
        from ge.graph.node import Node

        node_ptr = esb_lib.EsGetProducer(self._handle)
        if not node_ptr:
            raise RuntimeError("Failed to get producer node")

        return Node._create_from(ctypes.c_void_p(node_ptr), owns_handle=False)

    def _get_owner_builder(self) -> 'GraphBuilder':
        """Get the owner builder from this tensor. (internal use by e.g es generated api)

        Returns:
            GraphBuilder object representing the builder.
            The returned GraphBuilder object is a snapshot and does not own the underlying pointer.

        Raises:
            RuntimeError: If getting builder fails.
        """

        from ge.es.graph_builder import GraphBuilder

        graph_builder_ptr = esb_lib.EsGetOwnerBuilder(self._handle)
        if not graph_builder_ptr:
            raise RuntimeError("Failed to get owner builder")

        return GraphBuilder._create_from(graph_builder_ptr, owns_handle=False)
