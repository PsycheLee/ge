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

"""Graph module for GraphEngine graph operations."""

import ctypes
from typing import List, Optional, Any
from ge._capi.pygraph_wrapper import graph_lib
from .node import Node
from ._attr import _AttrValue


class Graph:
    """Graph class for GraphEngine graph operations.

    This class provides a Pythonic interface for graph operations
    using the GraphEngine C API.

    Example:
        >>> graph = Graph("my_graph")
        >>> nodes = graph.get_all_nodes()
        >>> attr = graph.get_attr("some_attr")
        >>> graph.set_attr("new_attr", attr_value)
    """

    def __init__(self,
                 name: Optional[str] = "graph") -> None:
        """Initialize a Graph.

        Args:
            name: Graph name (optional).

        Raises:
            TypeError: If name is not a string.
            RuntimeError: If graph creation fails.
        """
        if not isinstance(name, str):
            raise TypeError("Graph name must be a string")

        name_bytes = name.encode('utf-8')
        self._handle = graph_lib.GeApiWrapper_Graph_CreateGraph(name_bytes)
        if not self._handle:
            raise RuntimeError("Failed to create Graph")

    def __del__(self) -> None:
        """Clean up resources."""
        graph_lib.GeApiWrapper_Graph_DestroyGraph(self._handle)  # _handle must be valid
        self._handle = None

    def __copy__(self) -> None:
        """Copy is not supported."""
        raise RuntimeError("Graph does not support copy")

    def __deepcopy__(self, memodict) -> None:
        """Deep copy is not supported."""
        raise RuntimeError("Graph does not support deepcopy")

    @classmethod
    def _create_from(cls, handle: ctypes.c_void_p) -> 'Graph':
        """Create Graph object from C++ pointer.(internal use only by e.g GraphBuilder.build(),
         do not use this method directly)

        Args:
            handle: C++ Graph object pointer.

        Returns:
            Graph object.

        Raises:
            ValueError: If pointer is None.
        """
        if not handle:
            raise ValueError("Graph pointer cannot be None")
        instance = cls.__new__(cls)
        instance._handle = handle
        return instance

    @property
    def name(self) -> str:
        """Get graph name.

        Returns:
            Graph name.

        Raises:
            RuntimeError: If name retrieval fails.
        """
        c_str = graph_lib.GeApiWrapper_Graph_GetName(self._handle)
        if not c_str:
            raise RuntimeError("Failed to get Graph name")

        try:
            return ctypes.string_at(c_str).decode('utf-8')
        finally:
            graph_lib.GeApiWrapper_FreeString(c_str)

    def get_all_nodes(self) -> List[Node]:
        """Get all nodes in the graph.

        Returns:
            List of Node objects.
        """
        node_num = ctypes.c_size_t()
        nodes = graph_lib.GeApiWrapper_Graph_GetAllNodes(self._handle, ctypes.byref(node_num))
        if not nodes:
            return []

        try:
            return [Node._create_from(nodes[i]) for i in range(node_num.value)]
        finally:
            graph_lib.GeApiWrapper_GNode_FreeGNodeArray(nodes)

    def get_attr(self, key: str) -> Any:
        """Get graph attribute.

        Args:
            key: Attribute name.

        Returns:
            AttrValue object.

        Raises:
            TypeError: If key is not a string.
            RuntimeError: If attribute retrieval fails.
        """
        if not isinstance(key, str):
            raise TypeError("Attribute key must be a string")

        attr_value = _AttrValue()
        key_bytes = key.encode('utf-8')

        ret = graph_lib.GeApiWrapper_Graph_GetAttr(self._handle, key_bytes, attr_value._av_ptr)
        if ret != 0:  # GRAPH_SUCCESS
            raise RuntimeError(f"Failed to get attribute '{key}' from Graph {self.name}")
        return attr_value.get_value()

    def set_attr(self, key: str, value: Any) -> None:
        """Set graph attribute.

        Args:
            key: Attribute name.
            value: Attribute value.

        Raises:
            TypeError: If arguments have wrong types.
            RuntimeError: If attribute setting fails.
        """
        if not isinstance(key, str):
            raise TypeError("Attribute key must be a string")

        key_bytes = key.encode('utf-8')
        attr_value = _AttrValue()
        attr_value.set_value(value)
        ret = graph_lib.GeApiWrapper_Graph_SetAttr(self._handle, key_bytes, attr_value._av_ptr)
        if ret != 0:  # GRAPH_SUCCESS
            raise RuntimeError(f"Failed to set attribute '{key}' on Graph {self.name}")

    def dump_to_onnx(self, path: str = ".", suffix: str = "") -> None:
        """Dump graph to ONNX pbtxt format.

        Args:
            path: Directory path to save the ONNX file. Defaults to current directory.
            suffix: Suffix to append to the filename. Defaults to empty string. eg: xxxx
            If path and suffix is not empty, the file name will be like: path/ge_onnx_00000_graph_0_xxxx.pbtxt
        
        Raises:
            TypeError: If path or suffix is not a string.
            RuntimeError: If dump operation fails.
        """
        if not isinstance(path, str):
            raise TypeError("Path must be a string")
        if not isinstance(suffix, str):
            raise TypeError("Suffix must be a string")

        path_bytes = path.encode('utf-8')
        suffix_bytes = suffix.encode('utf-8')

        ret = graph_lib.GeApiWrapper_Graph_Dump_To_Onnx(
            self._handle,
            path_bytes,
            suffix_bytes
        )

        if ret != 0:
            raise RuntimeError(f"Failed to dump graph: {self.name} to ONNX format at {path}")
