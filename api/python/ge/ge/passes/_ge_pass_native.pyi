# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ge.graph import Graph, Node, Tensor

__all__: list[str] = [
    'MatchResult',
    'PassContext',
    'Pattern',
    'PatternMatcherConfig',
    'PatternMatcherConfigBuilder',
    'SubgraphBoundary',
    'SubgraphInput',
    'SubgraphOutput',
    'SubgraphRewriter',
    'borrow_match_result',
    'borrow_node',
    'clone_pattern_matcher_config',
    'release_graph',
]


class PassContext:
    """Pass context view on Python side."""
    
    def get_pass_name(self) -> str:
        """Get pass name."""
        ...
    
    def get_error_message(self) -> str:
        """Get error message."""
        ...
    
    def set_error_message(self, message: str) -> None:
        """Set error message."""
        ...
    
    def set_pass_name(self, name: str) -> None:
        """Set pass name."""
        ...
    
    def get_option_value(self, key: str) -> str:
        """Get compilation option."""
        ...


class PatternMatcherConfig:
    """Pattern matcher configuration."""
    
    def is_enable_const_value_match(self) -> bool:
        """Check if const value matching is enabled."""
        ...
    
    def is_enable_ir_attr_match(self) -> bool:
        """Check if IR attribute matching is enabled."""
        ...


class PatternMatcherConfigBuilder:
    """Pattern matcher configuration builder."""
    
    def __init__(self) -> None:
        """Initialize configuration builder."""
        ...
    
    def enable_const_value_match(self) -> PatternMatcherConfigBuilder:
        """Enable const value matching."""
        ...
    
    def enable_ir_attr_match(self) -> PatternMatcherConfigBuilder:
        """Enable IR attribute matching."""
        ...
    
    def build(self) -> PatternMatcherConfig:
        """Build pattern matcher configuration."""
        ...


class Pattern:
    """Pattern template used for matching in target graph."""
    
    def __init__(self, graph: Graph) -> None:
        """Initialize Pattern from a pattern graph."""
        ...
    
    def capture_tensor(self, source: Node, index: int | None = None) -> Pattern:
        """Record a capture tensor."""
        ...
    
    def get_captured_tensors(self) -> list[Node]:
        """Get captured tensor list."""
        ...
    
    def is_valid(self) -> bool:
        """Check if the object is valid."""
        ...
    
    def release(self) -> int:
        """Release resource ownership."""
        ...


class MatchResult:
    """Pattern matching result."""
    
    def __str__(self) -> str:
        """Return string representation of match result."""
        ...
    
    def _invalidate(self) -> None:
        """Mark match result as invalid (internal use)."""
        ...
    
    def get_matched_nodes(self) -> list[Node]:
        """Get list of matched nodes."""
        ...
    
    def get_captured_tensor(self, capture_index: int) -> Node:
        """Get captured tensor at specified index."""
        ...
    
    def get_pattern_graph_name(self) -> str:
        """Get pattern graph name."""
        ...


class SubgraphInput:
    """Describe a subgraph input (one input can correspond to multiple node inputs on boundary)."""
    
    @typing.overload
    def __init__(self) -> None:
        """Initialize empty SubgraphInput."""
        ...
    
    @typing.overload
    def __init__(self, node_inputs: typing.Iterable[tuple[Node, int]]) -> None:
        """Initialize SubgraphInput from iterable of (node, index) tuples."""
        ...
    
    def add_input(self, node: Node, out_index: int) -> int:
        """Append an input anchor."""
        ...


class SubgraphOutput:
    """Describe a subgraph output."""
    
    @typing.overload
    def __init__(self) -> None:
        """Initialize empty SubgraphOutput."""
        ...
    
    @typing.overload
    def __init__(self, node: Node, out_index: int) -> None:
        """Initialize SubgraphOutput with output anchor."""
        ...
    
    def set_output(self, node: Node, out_index: int) -> int:
        """Set output anchor."""
        ...


class SubgraphBoundary:
    """Describe input/output boundary of subgraph to be replaced."""
    
    def __init__(self) -> None:
        """Initialize empty SubgraphBoundary."""
        ...
    
    def add_input(self, index: int, input: SubgraphInput) -> int:
        """Bind the index-th boundary input to SubgraphInput."""
        ...
    
    def add_output(self, index: int, output: SubgraphOutput) -> int:
        """Bind the index-th boundary output to SubgraphOutput."""
        ...


class SubgraphRewriter:
    """Subgraph rewriter."""
    
    @staticmethod
    def replace(boundary: SubgraphBoundary, replacement: Graph) -> int:
        """Execute subgraph replacement."""
        ...


def borrow_match_result(match_result_handle: int) -> MatchResult:
    """Borrow match result from native handle."""
    ...


def borrow_node(node_handle: int) -> Node:
    """Borrow node from native handle."""
    ...


def clone_pattern_matcher_config(config: PatternMatcherConfig) -> int:
    """Clone pattern matcher configuration."""
    ...


def release_graph(graph: Graph) -> int:
    """Release graph resource ownership."""
    ...