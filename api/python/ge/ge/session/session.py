#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Session module for GraphEngine graph operations."""

import ctypes
from typing import List, Optional
from ge._capi.pygraph_wrapper import graph_lib
from ge._capi.pysession_wrapper import session_lib
from ge.allocator import Allocator, MemBlock
from ge.graph.graph import Graph
from ge.graph.tensor import Tensor

MALLOC_FUNC_T = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
FREE_FUNC_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)
MALLOC_ADVISE_FUNC_T = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
GET_ADDR_FUNC_T = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
ON_DESTROY_FUNC_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

# Global registry that prevents Python callback objects from being GC'd while
# the C++ PyCallbackAllocator is still alive. Entries are removed by the
# C++ destructor callback (on_destroy_func), not by Session.__del__.
_prevent_gc: dict = {}  # prevent_gc_key -> _AllocatorCCallbacks


class _AllocatorCCallbacks:
    """Bridges a Python Allocator to C function-pointer callbacks via ctypes."""

    def __init__(self, allocator: Allocator):
        self._allocator = allocator
        self._blocks: dict[int, MemBlock] = {}

        def _malloc(_py_obj, size):
            blk = self._allocator.malloc(size)
            key = id(blk)
            self._blocks[key] = blk
            return key

        def _free(_py_obj, block_key):
            blk = self._blocks.pop(block_key, None)
            if blk is not None:
                self._allocator.free(blk)

        def _malloc_advise(_py_obj, size, addr):
            blk = self._allocator.malloc_advise(size, addr)
            key = id(blk)
            self._blocks[key] = blk
            return key

        def _get_addr(block_key):
            blk = self._blocks.get(block_key)
            return blk.addr if blk else 0

        self.c_malloc = MALLOC_FUNC_T(_malloc)
        self.c_free = FREE_FUNC_T(_free)
        self.c_malloc_advise = MALLOC_ADVISE_FUNC_T(_malloc_advise)
        self.c_get_addr = GET_ADDR_FUNC_T(_get_addr)


def _on_allocator_destroy(prevent_gc_key):
    """Called from C++ ~PyCallbackAllocator to release Python callback refs."""
    _prevent_gc.pop(prevent_gc_key, None)


_c_on_allocator_destroy = ON_DESTROY_FUNC_T(_on_allocator_destroy)


def _str_list_to_c_array(python_list: list):
    size = len(python_list)
    c_array = (ctypes.c_char_p * size)()
    for i, item in enumerate(python_list):
        c_array[i] = item.encode('utf-8')
    return c_array


def _tensor_list_to_c_array(tensors: List[Tensor]):
    handles = [ctypes.cast(tensor._handle, ctypes.c_void_p) for tensor in tensors]
    arr_type = ctypes.c_void_p * len(handles)
    return arr_type(*handles)


def _tensor_ptr_array_to_list(tensor_ptrs, tensor_num: int) -> List[Tensor]:
    try:
        return [Tensor._create_from(tensor_ptrs[i]) for i in range(tensor_num)]
    finally:
        graph_lib.GeApiWrapper_Tensor_FreeTensorArray(tensor_ptrs)


class Session:
    """Session class for session operations.

    This class provides a Pythonic interface for session operations
    using the session C API.
    """

    def __init__(self, options: Optional[dict] = None) -> None:
        """Session Initialize a Session"""
        self._handle = None
        self._owns_handle = False
        self._default_allocator_streams = set()
        if options is None:
            self._handle = session_lib.GeApiWrapper_Session_CreateSession()
        elif isinstance(options, dict):
            keys = [k for k in options.keys()]
            values = [v for v in options.values()]
            c_array_key = _str_list_to_c_array(keys)
            c_array_value = _str_list_to_c_array(values)
            c_array_key_ptr = ctypes.cast(c_array_key, ctypes.POINTER(ctypes.c_char_p))
            c_value_key_ptr = ctypes.cast(c_array_value, ctypes.POINTER(ctypes.c_char_p))
            self._handle = session_lib.GeApiWrapper_Session_CreateSessionWithOptions(c_array_key_ptr, c_value_key_ptr,
                                                                                     len(keys))
        else:
            raise TypeError("option must be a dictionary")
        if not self._handle:
            raise RuntimeError("Failed to create session")
        self._owns_handle = True

    def __del__(self) -> None:
        """Clean up resources."""
        for stream in list(self._default_allocator_streams):
            session_lib.GeApiWrapper_Session_UnregisterExternalAllocator(self._handle, ctypes.c_void_p(stream))
        self._default_allocator_streams.clear()
        if self._owns_handle:
            session_lib.GeApiWrapper_Session_DestroySession(self._handle)
            self._handle = None

    def __copy__(self) -> None:
        """Copy is not supported."""
        raise RuntimeError("Session does not support copy")

    def __deepcopy__(self, session) -> None:
        """Deep copy is not supported."""
        raise RuntimeError("Session does not support deepcopy")

    def _ensure_default_allocator(self, stream: int) -> None:
        """Register a default allocator if none exists."""
        if stream in self._default_allocator_streams or session_lib.GeApiWrapper_HasExternalAllocator(ctypes.c_void_p(stream)):
            return
        ret = session_lib.GeApiWrapper_Session_RegisterDefaultAllocator(
            self._handle, ctypes.c_void_p(stream))
        if ret != 0:
            raise RuntimeError(f"Failed to register default allocator for stream {stream}")
        self._default_allocator_streams.add(stream)

    def register_external_allocator(self, stream: int, allocator: Allocator) -> None:
        """Register a custom external allocator for the given stream.

        The allocator's lifetime is managed by the caller. Call
        unregister_external_allocator() to detach it — but only after all
        output tensors allocated by this allocator have been closed via
        Tensor.close().

        Args:
            stream: Stream handle (integer address).
            allocator: An Allocator subclass instance.
        """
        if isinstance(stream, bool) or not isinstance(stream, int):
            raise TypeError("stream must be an integer")
        if not isinstance(allocator, Allocator):
            raise TypeError("allocator must be an Allocator instance")
        cb = _AllocatorCCallbacks(allocator)
        prevent_gc_key = id(cb)
        _prevent_gc[prevent_gc_key] = cb
        ret = session_lib.GeApiWrapper_Session_RegisterCustomAllocator(
            self._handle, ctypes.c_void_p(stream),
            cb.c_malloc, cb.c_free, cb.c_malloc_advise, cb.c_get_addr,
            _c_on_allocator_destroy, ctypes.c_void_p(prevent_gc_key)
        )
        if ret != 0:
            _prevent_gc.pop(prevent_gc_key, None)
            raise RuntimeError(f"Failed to register allocator for stream 0x{stream:x}")

    def unregister_external_allocator(self, stream: int) -> None:
        """Unregister the external allocator for the given stream.

        For custom allocators, all output tensors from this stream must be
        closed via Tensor.close() before calling this method.

        Args:
            stream: Stream handle (integer address).
        """
        if isinstance(stream, bool) or not isinstance(stream, int):
            raise TypeError("stream must be an integer")
        ret = session_lib.GeApiWrapper_Session_UnregisterExternalAllocator(
            self._handle, ctypes.c_void_p(stream))
        self._default_allocator_streams.discard(stream)
        if ret != 0:
            raise RuntimeError(f"Failed to unregister allocator for stream 0x{stream:x}")

    def add_graph(self, graph_id: int, add_graph: Graph, options: dict = None) -> None:
        if not isinstance(graph_id, int):
            raise TypeError("Graph_id must be an integer")
        if not isinstance(add_graph, Graph):
            raise TypeError("Add_graph must be a Graph")
        if options is None:
            ret = session_lib.GeApiWrapper_Session_AddGraph(self._handle, ctypes.c_uint32(graph_id), add_graph._handle)
        elif not isinstance(options, dict):
            raise TypeError("options must be a dictionary")
        else:
            keys = [k for k in options.keys()]
            values = [v for v in options.values()]
            c_array_key = _str_list_to_c_array(keys)
            c_array_value = _str_list_to_c_array(values)
            c_array_key_ptr = ctypes.cast(c_array_key, ctypes.POINTER(ctypes.c_char_p))
            c_value_key_ptr = ctypes.cast(c_array_value, ctypes.POINTER(ctypes.c_char_p))
            ret = session_lib.GeApiWrapper_Session_AddGraphWithOptions(self._handle, ctypes.c_uint32(graph_id),
                                                                       add_graph._handle,
                                                                       c_array_key_ptr, c_value_key_ptr, len(keys))
        if ret != 0:
            raise RuntimeError(f"Failed to add graph, graph_id is {graph_id}")
        return ret

    def remove_graph(self, graph_id: int) -> None:
        if not isinstance(graph_id, int):
            raise TypeError("Graph_id must be an integer")
        ret = session_lib.GeApiWrapper_Session_RemoveGraph(self._handle, ctypes.c_uint32(graph_id))
        if ret != 0:
            raise RuntimeError(f"Failed to remove graph, graph_id is {graph_id}")

    def compile_graph(self, graph_id: int) -> None:
        if not isinstance(graph_id, int):
            raise TypeError("Graph_id must be an integer")
        ret = session_lib.GeApiWrapper_Session_CompileGraph(self._handle, ctypes.c_uint32(graph_id))
        if ret != 0:
            raise RuntimeError(f"Failed to compile graph, graph_id is {graph_id}")

    def run_graph(self, graph_id: int, inputs: List[Tensor]) -> List[Tensor]:
        if not isinstance(graph_id, int):
            raise TypeError("Graph_id must be an integer")
        if not all(isinstance(input_tensor, Tensor) for input_tensor in inputs):
            raise TypeError("All elements in inputs must be the type of Tensor")
        arr = _tensor_list_to_c_array(inputs)
        tensor_num = ctypes.c_size_t()
        output_tensors = session_lib.GeApiWrapper_Session_RunGraph(self._handle, ctypes.c_uint32(graph_id), arr,
                                                                   len(inputs), ctypes.byref(tensor_num))
        if not output_tensors:
            raise RuntimeError(f"Failed to run graph, graph_id is {graph_id}")
        return _tensor_ptr_array_to_list(output_tensors, tensor_num.value)

    def run_graph_with_stream_async(self, graph_id: int, stream: int, inputs: List[Tensor]) -> List[Tensor]:
        if not isinstance(graph_id, int):
            raise TypeError("Graph_id must be an integer")
        if isinstance(stream, bool) or not isinstance(stream, int):
            raise TypeError("Stream must be an integer")
        if not isinstance(inputs, list):
            raise TypeError("inputs must be a list of Tensor")
        if not all(isinstance(input_tensor, Tensor) for input_tensor in inputs):
            raise TypeError("All elements in inputs must be the type of Tensor")

        self._ensure_default_allocator(stream)
        arr = _tensor_list_to_c_array(inputs)
        tensor_num = ctypes.c_size_t()
        output_tensors = session_lib.GeApiWrapper_Session_RunGraphWithStreamAsync(self._handle,
            ctypes.c_uint32(graph_id), ctypes.c_void_p(stream), arr, len(inputs), ctypes.byref(tensor_num)
        )
        if not output_tensors:
            raise RuntimeError(f"Failed to run graph with stream async, graph_id is {graph_id}")
        return _tensor_ptr_array_to_list(output_tensors, tensor_num.value)
