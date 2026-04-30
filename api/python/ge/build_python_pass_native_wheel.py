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

"""Build the Python pass native artifact wheel."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import posixpath
from pathlib import Path
from typing import Iterable, List, Tuple
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


DIST_NAME = "ge_py_pass_bridge"
PACKAGE_NAME = "ge-py-pass-bridge"


def _normalized_time() -> Tuple[int, int, int, int, int, int]:
    return 2026, 1, 1, 0, 0, 0


def _write_text(zf: ZipFile, arcname: str, content: str) -> None:
    info = ZipInfo(arcname, _normalized_time())
    info.compress_type = ZIP_DEFLATED
    zf.writestr(info, content.encode("utf-8"))


def _write_file(zf: ZipFile, arcname: str, file_path: Path) -> None:
    info = ZipInfo(arcname, _normalized_time())
    info.compress_type = ZIP_DEFLATED
    zf.writestr(info, file_path.read_bytes())


def _hash_bytes(content: bytes) -> str:
    digest = hashlib.sha256(content).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _iter_artifact_files(artifact_dir: Path, artifact_set_name: str) -> Iterable[Tuple[str, Path]]:
    base = posixpath.join("ge", "passes", "python_pass_artifacts", artifact_set_name)
    for file_path in sorted(artifact_dir.rglob("*")):
        if file_path.is_file():
            rel_path = file_path.relative_to(artifact_dir).as_posix()
            yield posixpath.join(base, rel_path), file_path


def _record_line(arcname: str, content: bytes) -> Tuple[str, str, str]:
    return arcname, _hash_bytes(content), str(len(content))


def _make_record(rows: List[Tuple[str, str, str]], record_name: str) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    writer.writerow((record_name, "", ""))
    return output.getvalue()


def build_wheel(args: argparse.Namespace) -> Path:
    artifact_dir = Path(args.artifact_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_set_name = f"{args.python_tag}-{args.platform_tag}"
    wheel_tag = f"{args.python_tag}-{args.python_tag}-{args.wheel_platform}"
    dist_info = f"{DIST_NAME}-{args.version}.dist-info"
    wheel_name = f"{DIST_NAME}-{args.version}-{wheel_tag}.whl"
    wheel_path = output_dir / wheel_name
    record_rows: List[Tuple[str, str, str]] = []

    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {PACKAGE_NAME}\n"
        f"Version: {args.version}\n"
        "Summary: GraphEngine Python pass native artifacts\n"
        "Requires-Dist: ge-py ==0.0.1\n"
    )
    wheel = (
        "Wheel-Version: 1.0\n"
        "Generator: ge-python-pass-native-wheel\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {wheel_tag}\n"
    )

    with ZipFile(wheel_path, "w") as zf:
        for arcname, file_path in _iter_artifact_files(artifact_dir, artifact_set_name):
            content = file_path.read_bytes()
            _write_file(zf, arcname, file_path)
            record_rows.append(_record_line(arcname, content))

        metadata_name = posixpath.join(dist_info, "METADATA")
        wheel_meta_name = posixpath.join(dist_info, "WHEEL")
        record_name = posixpath.join(dist_info, "RECORD")
        _write_text(zf, metadata_name, metadata)
        record_rows.append(_record_line(metadata_name, metadata.encode("utf-8")))
        _write_text(zf, wheel_meta_name, wheel)
        record_rows.append(_record_line(wheel_meta_name, wheel.encode("utf-8")))
        _write_text(zf, record_name, _make_record(record_rows, record_name))
    return wheel_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--python-tag", required=True)
    parser.add_argument("--platform-tag", required=True)
    parser.add_argument("--wheel-platform", required=True)
    parser.add_argument("--version", default="0.0.1")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    wheel_path = build_wheel(parse_args())
    print(os.fspath(wheel_path))


if __name__ == "__main__":
    main()
