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

"""Build a temporary Python pass bridge artifact set for the running Python."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

if __package__:
    from ._artifact_utils import BRIDGE_ABI_VERSION
    from ._artifact_utils import PythonPassArtifact
    from ._artifact_utils import current_platform_tag
    from ._artifact_utils import current_python_tag
    from ._artifact_utils import load_artifact_manifest
else:
    artifact_utils_spec = importlib.util.spec_from_file_location(
        "_ge_pass_artifact_utils_direct",
        Path(__file__).resolve().with_name("_artifact_utils.py"),
    )
    if artifact_utils_spec is None or artifact_utils_spec.loader is None:
        raise RuntimeError("Cannot load python pass artifact utils")
    artifact_utils = importlib.util.module_from_spec(artifact_utils_spec)
    sys.modules[artifact_utils_spec.name] = artifact_utils
    artifact_utils_spec.loader.exec_module(artifact_utils)
    BRIDGE_ABI_VERSION = artifact_utils.BRIDGE_ABI_VERSION
    PythonPassArtifact = artifact_utils.PythonPassArtifact
    current_platform_tag = artifact_utils.current_platform_tag
    current_python_tag = artifact_utils.current_python_tag
    load_artifact_manifest = artifact_utils.load_artifact_manifest


BRIDGE_SOURCES = (
    "compiler/graph/fusion/pass/python_pass_pybind_bridge.cc",
)
NATIVE_SOURCES = (
    "api/python/ge/ge/passes/native_bindings/module.cc",
    "api/python/ge/ge/passes/native_bindings/pass_context_binding.cc",
    "api/python/ge/ge/passes/native_bindings/pattern_binding.cc",
    "api/python/ge/ge/passes/native_bindings/match_result_binding.cc",
    "api/python/ge/ge/passes/native_bindings/pattern_matcher_config_binding.cc",
    "api/python/ge/ge/passes/native_bindings/graph_handle_binding.cc",
    "api/python/ge/ge/passes/native_bindings/graph_rewriter_binding.cc",
)
REQUIRED_LIBS = ("ge_common", "graph", "register", "ge_compiler", "unified_dlog")


class CodegenError(RuntimeError):
    pass


def _dedup_existing(paths: Iterable[Path]) -> List[Path]:
    result: List[Path] = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if not resolved.exists() or resolved in seen:
            continue
        seen.add(resolved)
        result.append(resolved)
    return result


def _module_dir() -> Path:
    return Path(__file__).resolve().parent


def _source_root() -> Path:
    bundled_root = _module_dir() / "_fallback_codegen" / "sources"
    if (bundled_root / BRIDGE_SOURCES[0]).is_file():
        return bundled_root
    for parent in _module_dir().parents:
        if (parent / BRIDGE_SOURCES[0]).is_file():
            return parent
    raise CodegenError("Cannot find python pass fallback source bundle")


def _infer_cann_root(ge_package_dir: Path) -> Optional[Path]:
    ge_dir = ge_package_dir.resolve()
    if ge_dir.name == "ge" and ge_dir.parent.name == "site-packages" and ge_dir.parent.parent.name == "python":
        return ge_dir.parent.parent.parent
    for env_name in ("ASCEND_INSTALL_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        env_root = os.environ.get(env_name)
        if env_root:
            return Path(env_root)
    return None


def _python_include_dir() -> Path:
    include_dir = sysconfig.get_path("include") or sysconfig.get_config_var("INCLUDEPY")
    if not include_dir:
        raise CodegenError("Cannot resolve current Python include directory")
    return Path(include_dir)


def _python_library() -> Path:
    version = sysconfig.get_config_var("VERSION") or ""
    libdir = sysconfig.get_config_var("LIBDIR") or ""
    candidates = [
        sysconfig.get_config_var("LDLIBRARY"),
        sysconfig.get_config_var("INSTSONAME"),
        sysconfig.get_config_var("LIBRARY"),
        f"libpython{version}.so.1.0" if version else "",
        f"libpython{version}.so" if version else "",
    ]
    for name in candidates:
        if not name or not libdir:
            continue
        candidate = Path(libdir) / name
        if candidate.is_file() and ".so" in candidate.name:
            return candidate.resolve()
    raise CodegenError("Cannot resolve current Python shared library")


def _pybind11_include_dir() -> Path:
    try:
        import pybind11  # type: ignore
    except ImportError as err:
        raise CodegenError("pybind11 is required for python pass fallback codegen") from err
    return Path(pybind11.get_include())


def _candidate_cann_include_dirs(cann_root: Optional[Path]) -> Iterable[Path]:
    if cann_root is None:
        return []
    return (
        cann_root / "include",
        cann_root / "include" / "external",
        cann_root / "include" / "graph",
        cann_root / "include" / "register",
        cann_root / "include" / "mmpa",
        cann_root / "pkg_inc",
        cann_root / "pkg_inc" / "base",
        cann_root / "pkg_inc" / "common",
        cann_root / "pkg_inc" / "common" / "ge_common",
        cann_root / "pkg_inc" / "graph",
        cann_root / "pkg_inc" / "graph" / "utils",
    )


def _include_dirs(source_root: Path, cann_root: Optional[Path]) -> List[Path]:
    source_dirs = (
        source_root,
        source_root / "inc",
        source_root / "inc" / "external",
        source_root / "inc" / "framework",
        source_root / "inc" / "graph_metadef",
        source_root / "inc" / "graph_metadef" / "external",
        source_root / "inc" / "graph_metadef" / "graph",
        source_root / "inc" / "graph_metadef" / "graph" / "utils",
        source_root / "inc" / "graph_metadef" / "register",
        source_root / "compiler" / "graph" / "fusion" / "pass",
        source_root / "api" / "python" / "ge" / "ge" / "passes" / "native_bindings",
        source_root / "graph_metadef" / "register",
    )
    return _dedup_existing([
        _python_include_dir(),
        _pybind11_include_dir(),
        *source_dirs,
        *_candidate_cann_include_dirs(cann_root),
    ])


def _candidate_library_dirs(cann_root: Optional[Path]) -> Iterable[Path]:
    machine = platform.machine()
    dirs: List[Path] = []
    if cann_root is not None:
        dirs.extend([
            cann_root / "lib64",
            cann_root / "devlib",
            cann_root / "devlib" / machine,
            cann_root / "devlib" / "linux" / machine,
            cann_root / "x86_64-linux" / "lib64",
            cann_root / "x86_64-linux" / "devlib",
            cann_root / "x86_64-linux" / "devlib" / machine,
            cann_root / "x86_64-linux" / "devlib" / "linux" / machine,
        ])
    return dirs


def _find_library(lib_name: str, cann_root: Optional[Path]) -> Path:
    filename = f"lib{lib_name}.so"
    for lib_dir in _candidate_library_dirs(cann_root):
        candidate = lib_dir / filename
        if candidate.is_file():
            return candidate.resolve()
    raise CodegenError(f"Cannot resolve required CANN library: {filename}")


def _library_files(cann_root: Optional[Path]) -> Dict[str, Path]:
    return {name: _find_library(name, cann_root) for name in REQUIRED_LIBS}


def _cmake_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace("\"", "\\\"")


def _cmake_list(paths: Iterable[Path]) -> str:
    return "\n".join(f'    "{_cmake_quote(path)}"' for path in paths)


def _write_cmake_lists(source_dir: Path, source_root: Path, artifact_dir: Path, include_dirs: List[Path],
                       libraries: Dict[str, Path], python_lib: Path) -> None:
    bridge_sources = [source_root / source for source in BRIDGE_SOURCES]
    native_sources = [source_root / source for source in NATIVE_SOURCES]
    cmake_content = f"""
cmake_minimum_required(VERSION 3.16)
project(ge_python_pass_fallback LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

set(GE_PASS_INCLUDE_DIRS
{_cmake_list(include_dirs)}
)

add_library(ge_python_pass_bridge SHARED
{_cmake_list(bridge_sources)}
)
set_target_properties(ge_python_pass_bridge PROPERTIES
    OUTPUT_NAME "ge_python_pass_bridge"
    LIBRARY_OUTPUT_DIRECTORY "{_cmake_quote(artifact_dir)}"
)
target_include_directories(ge_python_pass_bridge PRIVATE ${{GE_PASS_INCLUDE_DIRS}})
target_compile_definitions(ge_python_pass_bridge PRIVATE
    PROTOBUF_INLINE_NOT_IN_HEADERS=0
    _GLIBCXX_USE_CXX11_ABI=0
    google=ascend_private
)
target_compile_options(ge_python_pass_bridge PRIVATE
    -Wall -Wextra -Wno-float-equal -Wno-missing-field-initializers
)
target_link_libraries(ge_python_pass_bridge PRIVATE
    "{_cmake_quote(libraries["ge_common"])}"
    "{_cmake_quote(libraries["graph"])}"
    "{_cmake_quote(libraries["register"])}"
    "{_cmake_quote(libraries["unified_dlog"])}"
    "{_cmake_quote(python_lib)}"
)

add_library(_ge_pass_native MODULE
{_cmake_list(native_sources)}
)
set_target_properties(_ge_pass_native PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "{_cmake_quote(artifact_dir)}"
)
target_include_directories(_ge_pass_native PRIVATE ${{GE_PASS_INCLUDE_DIRS}})
target_compile_definitions(_ge_pass_native PRIVATE
    PYBIND11_NO_ASSERT_GIL_HELD_INCREF_DECREF
    _GLIBCXX_USE_CXX11_ABI=0
)
target_compile_options(_ge_pass_native PRIVATE
    -Wall -Wextra -Wno-float-equal -Wno-missing-field-initializers
)
target_link_libraries(_ge_pass_native PRIVATE
    "{_cmake_quote(libraries["graph"])}"
    "{_cmake_quote(libraries["register"])}"
    "{_cmake_quote(libraries["ge_compiler"])}"
)
target_link_options(_ge_pass_native PRIVATE
    -Wl,--export-dynamic
)
"""
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "CMakeLists.txt").write_text(cmake_content, encoding="utf-8")


def _run_command(command: List[str], cwd: Path) -> None:
    completed = subprocess.run(command, cwd=os.fspath(cwd), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise CodegenError(completed.stdout)


def _write_manifest(artifact_dir: Path, python_tag: str, platform_tag: str, bridge_abi: int) -> Path:
    manifest = {
        "python_tag": python_tag,
        "platform": platform_tag,
        "bridge_abi": bridge_abi,
        "artifacts": {
            "bridge": "libge_python_pass_bridge.so",
            "native": "_ge_pass_native.so",
        },
    }
    manifest_path = artifact_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def build_artifact_set(ge_package_dir: Path, output_root: Path, python_tag: str,
                       platform_tag: str, bridge_abi: int) -> Path:
    source_root = _source_root()
    artifact_dir = output_root / f"{python_tag}-{platform_tag}"
    cmake_source_dir = output_root / "cmake"
    cmake_build_dir = output_root / "build"
    cann_root = _infer_cann_root(ge_package_dir)
    include_dirs = _include_dirs(source_root, cann_root)
    libraries = _library_files(cann_root)
    _write_cmake_lists(cmake_source_dir, source_root, artifact_dir, include_dirs, libraries, _python_library())
    cmake = shutil.which("cmake")
    if cmake is None:
        raise CodegenError("cmake is required for python pass fallback codegen")
    _run_command([cmake, "-S", os.fspath(cmake_source_dir), "-B", os.fspath(cmake_build_dir),
                  "-DCMAKE_BUILD_TYPE=Release"], output_root)
    _run_command([cmake, "--build", os.fspath(cmake_build_dir), "-j2"], output_root)
    return _write_manifest(artifact_dir, python_tag, platform_tag, bridge_abi)


def ensure_artifact(output_root: Optional[Path] = None, ge_package_dir: Optional[Path] = None) -> PythonPassArtifact:
    ge_dir = ge_package_dir or _module_dir().parent
    root = output_root or Path(tempfile.mkdtemp(prefix="ge_python_pass_fallback_"))
    manifest_path = build_artifact_set(ge_dir, root, current_python_tag(), current_platform_tag(), BRIDGE_ABI_VERSION)
    artifact = load_artifact_manifest(manifest_path)
    if artifact is None:
        raise CodegenError(f"Generated python pass artifact manifest is invalid: {manifest_path}")
    return artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ge-package-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--python-tag", default=current_python_tag())
    parser.add_argument("--platform-tag", default=current_platform_tag())
    parser.add_argument("--bridge-abi", type=int, default=BRIDGE_ABI_VERSION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = build_artifact_set(Path(args.ge_package_dir), Path(args.output_root),
                                       args.python_tag, args.platform_tag, args.bridge_abi)
    print(os.fspath(manifest_path))


if __name__ == "__main__":
    main()
