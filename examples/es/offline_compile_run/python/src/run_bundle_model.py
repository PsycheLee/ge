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

import acl
import numpy as np

from common import (
    create_expected_output,
    create_mul_expected_output,
    create_sample_inputs,
    default_bundle_model_file,
)

ACL_SUCCESS = 0
ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def check_ret(name: str, ret: int) -> None:
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"Failed to execute {name}")


def bundle_load_from_file(model_path: str) -> int:
    if not isinstance(model_path, str):
        raise TypeError("model_path must be a string")
    bundle_id, ret = acl.mdl.bundle_load_from_file(model_path)
    if ret != ACL_SUCCESS:
        raise RuntimeError("Failed to load bundle model from file")
    return int(bundle_id)


def bundle_get_model_num(bundle_id: int) -> int:
    if not isinstance(bundle_id, int):
        raise TypeError("bundle_id must be an integer")
    model_num, ret = acl.mdl.bundle_get_model_num(bundle_id)
    if ret != ACL_SUCCESS:
        raise RuntimeError("Failed to get bundle model count")
    return int(model_num)


def bundle_get_model_id(bundle_id: int, index: int) -> int:
    if not isinstance(bundle_id, int):
        raise TypeError("bundle_id must be an integer")
    if not isinstance(index, int):
        raise TypeError("index must be an integer")
    model_id, ret = acl.mdl.bundle_get_model_id(bundle_id, index)
    if ret != ACL_SUCCESS:
        raise RuntimeError("Failed to get bundle model id")
    return int(model_id)


def bundle_get_model_ids(bundle_id: int):
    model_num = bundle_get_model_num(bundle_id)
    return [bundle_get_model_id(bundle_id, index) for index in range(model_num)]


def bundle_unload(bundle_id: int) -> None:
    if not isinstance(bundle_id, int):
        raise TypeError("bundle_id must be an integer")
    check_ret("acl.mdl.bundle_unload", acl.mdl.bundle_unload(bundle_id))


class AclBundleModelRunner:
    def __init__(self, model_path: Path, device_id: int) -> None:
        self.model_path = str(model_path)
        self.device_id = device_id
        self.acl_initialized = False
        self.device_set = False
        self.bundle_id = None
        self.model_ids = []

    def init(self) -> None:
        check_ret("acl.init", acl.init())
        self.acl_initialized = True
        check_ret("acl.rt.set_device", acl.rt.set_device(self.device_id))
        self.device_set = True

        self.bundle_id = bundle_load_from_file(self.model_path)
        self.model_ids = bundle_get_model_ids(self.bundle_id)

    def prepare_dataset(self, model_desc, io_type: str):
        if io_type == "input":
            io_num = acl.mdl.get_num_inputs(model_desc)
            get_size_by_index = acl.mdl.get_input_size_by_index
        else:
            io_num = acl.mdl.get_num_outputs(model_desc)
            get_size_by_index = acl.mdl.get_output_size_by_index

        dataset = acl.mdl.create_dataset()
        dataset_items = []
        for index in range(io_num):
            buffer_size = get_size_by_index(model_desc, index)
            buffer = None
            data_buffer = None
            try:
                buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_NORMAL_ONLY)
                check_ret(f"acl.rt.malloc({io_type})", ret)

                data_buffer = acl.create_data_buffer(buffer, buffer_size)
                if data_buffer is None:
                    raise RuntimeError(f"Failed to create data buffer for {io_type}")

                _, ret = acl.mdl.add_dataset_buffer(dataset, data_buffer)
                check_ret(f"acl.mdl.add_dataset_buffer({io_type})", ret)
                dataset_items.append({"buffer": buffer, "data_buffer": data_buffer, "size": buffer_size})
            except Exception:
                if data_buffer is not None:
                    check_ret(f"acl.destroy_data_buffer({io_type})", acl.destroy_data_buffer(data_buffer))
                if buffer is not None:
                    check_ret(f"acl.rt.free({io_type})", acl.rt.free(buffer))
                raise
        return dataset, dataset_items

    def _release_dataset(self, dataset, items, io_type: str) -> None:
        for item in items:
            if item.get("data_buffer") is not None:
                check_ret(f"acl.destroy_data_buffer({io_type})", acl.destroy_data_buffer(item["data_buffer"]))
                item["data_buffer"] = None
            if item.get("buffer") is not None:
                check_ret(f"acl.rt.free({io_type})", acl.rt.free(item["buffer"]))
                item["buffer"] = None
        if dataset is not None:
            check_ret(f"acl.mdl.destroy_dataset({io_type})", acl.mdl.destroy_dataset(dataset))

    def run_model(self, model_id: int, inputs):
        model_desc = acl.mdl.create_desc()
        input_dataset = None
        output_dataset = None
        input_data = []
        output_data = []
        try:
            check_ret("acl.mdl.get_desc", acl.mdl.get_desc(model_desc, model_id))
            input_dataset, input_data = self.prepare_dataset(model_desc, "input")
            output_dataset, output_data = self.prepare_dataset(model_desc, "output")

            if len(inputs) != len(input_data):
                raise RuntimeError(
                    f"Failed to validate input count, expected {len(input_data)}, got {len(inputs)}"
                )

            for index, input_array in enumerate(inputs):
                bytes_data = input_array.tobytes()
                bytes_ptr = acl.util.bytes_to_ptr(bytes_data)
                check_ret(
                    f"acl.rt.memcpy(input_{index})",
                    acl.rt.memcpy(
                        input_data[index]["buffer"],
                        input_data[index]["size"],
                        bytes_ptr,
                        len(bytes_data),
                        ACL_MEMCPY_HOST_TO_DEVICE,
                    ),
                )

            check_ret("acl.mdl.execute", acl.mdl.execute(model_id, input_dataset, output_dataset))

            outputs = []
            for index, item in enumerate(output_data):
                host_buffer, ret = acl.rt.malloc_host(item["size"])
                check_ret(f"acl.rt.malloc_host(output_{index})", ret)
                try:
                    check_ret(
                        f"acl.rt.memcpy(output_{index})",
                        acl.rt.memcpy(
                            host_buffer,
                            item["size"],
                            item["buffer"],
                            item["size"],
                            ACL_MEMCPY_DEVICE_TO_HOST,
                        ),
                    )
                    output_bytes = acl.util.ptr_to_bytes(host_buffer, item["size"])
                finally:
                    check_ret(f"acl.rt.free_host(output_{index})", acl.rt.free_host(host_buffer))

                dims, ret = acl.mdl.get_output_dims(model_desc, index)
                check_ret(f"acl.mdl.get_output_dims(output_{index})", ret)
                shape = tuple(dims["dims"][:dims["dimCount"]])
                outputs.append(np.frombuffer(output_bytes, dtype=np.float32).reshape(shape))
            return outputs
        finally:
            self._release_dataset(input_dataset, input_data, "input")
            self._release_dataset(output_dataset, output_data, "output")
            check_ret("acl.mdl.destroy_desc", acl.mdl.destroy_desc(model_desc))

    def release(self) -> None:
        if self.bundle_id is not None:
            bundle_unload(self.bundle_id)
            self.bundle_id = None
        self.model_ids = []

        if self.device_set:
            check_ret("acl.rt.reset_device", acl.rt.reset_device(self.device_id))
            self.device_set = False
        if self.acl_initialized:
            check_ret("acl.finalize", acl.finalize())
            self.acl_initialized = False


def parse_args():
    parser = argparse.ArgumentParser(description="Run ACL inference with the offline bundle OM model.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=default_bundle_model_file(),
        help="Offline bundle om file path.",
    )
    parser.add_argument("--device-id", type=int, default=0, help="Target device id.")
    return parser.parse_args()


def main():
    args = parse_args()
    runner = AclBundleModelRunner(Path(args.model_path), args.device_id)
    try:
        runner.init()
        if len(runner.model_ids) != 2:
            raise RuntimeError(
                f"Failed to validate bundle model count, expected 2, got {len(runner.model_ids)}"
            )

        print(f"[Info] Bundle model ids: {runner.model_ids}")

        add_outputs = runner.run_model(runner.model_ids[0], create_sample_inputs())
        add_expected = create_expected_output()
        print("[Info] Bundle output[0] from Add model:")
        print(add_outputs[0])
        if not np.allclose(add_outputs[0], add_expected):
            raise RuntimeError(
                f"Failed to verify Add model inference result.\nExpected:\n{add_expected}\nActual:\n{add_outputs[0]}"
            )

        mul_outputs = runner.run_model(runner.model_ids[1], create_sample_inputs())
        mul_expected = create_mul_expected_output()
        print("[Info] Bundle output[0] from Mul model:")
        print(mul_outputs[0])
        if not np.allclose(mul_outputs[0], mul_expected):
            raise RuntimeError(
                f"Failed to verify Mul model inference result.\nExpected:\n{mul_expected}\nActual:\n{mul_outputs[0]}"
            )

        print("[Success] Bundle ACL inference results match expectations.")
    finally:
        runner.release()


if __name__ == "__main__":
    main()
