#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

import argparse
from pathlib import Path

from ge.aclgrph import (
    GraphWithOptions,
    aclgrph_build_finalize,
    aclgrph_build_initialize,
    aclgrph_bundle_build_model,
    aclgrph_bundle_save_model,
)

from common import build_add_graph, build_mul_graph, default_bundle_model_file


def parse_args():
    parser = argparse.ArgumentParser(description="Build an offline bundle OM model from GE Python Graphs.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=default_bundle_model_file(),
        help="Output bundle om file path.",
    )
    parser.add_argument("--soc-version", type=str, default=None,
                        help="Target soc version, for example Ascend910B1.")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    global_options = {}
    if args.soc_version:
        global_options["ge.socVersion"] = args.soc_version

    initialized = False
    graph_with_options = [
        GraphWithOptions(build_add_graph(), {"input_format": "ND"}),
        GraphWithOptions(build_mul_graph(), {"input_format": "ND"}),
    ]

    try:
        aclgrph_build_initialize(global_options)
        initialized = True
        model = aclgrph_bundle_build_model(graph_with_options)
        print(f"[Info] Offline bundle model buffer length: {model.length} bytes")
        aclgrph_bundle_save_model(str(model_path), model)
        print(f"[Success] Offline bundle model generated: {model_path}")
    finally:
        if initialized:
            aclgrph_build_finalize()


if __name__ == "__main__":
    main()
