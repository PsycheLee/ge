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
import os
from pathlib import Path

from ge.aclgrph import aclgrph_build_finalize, aclgrph_build_initialize, aclgrph_build_model, aclgrph_save_model

from common import build_add_graph, default_model_path


def parse_args():
    parser = argparse.ArgumentParser(description="Build an offline OM model from a GE Python Graph.")
    parser.add_argument("--model-path", type=Path, default=default_model_path(),
                        help="Output om file path.")
    parser.add_argument("--soc-version", type=str, default=os.environ.get("GE_IR_SOC_VERSION"),
                        help="Target soc version, for example Ascend910B1.")
    return parser.parse_args()


def main():
    args = parse_args()
    # if not args.soc_version:
    #     raise ValueError("Failed to get soc version, please provide --soc-version or set GE_IR_SOC_VERSION")

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    # build_options = {"input_format": "ND"}
    # global_options = {"ge.socVersion": args.soc_version}
    global_options = {}
    build_options = {}
    graph = build_add_graph()
    initialized = False

    try:
        aclgrph_build_initialize(global_options)
        initialized = True
        model = aclgrph_build_model(graph, build_options)
        print(f"[Info] Offline model buffer length: {model.length} bytes")
        aclgrph_save_model(str(args.model_path), model)
        print(f"[Success] Offline model generated: {args.model_path}")
    finally:
        if initialized:
            aclgrph_build_finalize()


if __name__ == "__main__":
    main()
