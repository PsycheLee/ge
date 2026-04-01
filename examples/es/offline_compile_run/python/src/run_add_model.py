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

from common import create_expected_output, create_sample_inputs, default_model_path

ACL_SUCCESS = 0


def check_ret(name: str, ret: int) -> None:
    if ret != ACL_SUCCESS:
        raise RuntimeError(f"Failed to execute {name}")


class AclModelRunner:
    def __init__(self, model_path: Path, device_id: int) -> None:
        self.model_path = str(model_path)
        self.device_id = device_id
        self.acl_initialized = False
        self.device_set = False
        self.model_id = None
        self.model_desc = None
        self.input_dataset = None
        self.output_dataset = None
        self.input_data = []
        self.output_data = []

    def init(self) -> None:
        check_ret("acl.init", acl.init())
        self.acl_initialized = True
        check_ret("acl.rt.set_device", acl.rt.set_device(self.device_id))
        self.device_set = True

        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        check_ret("acl.mdl.load_from_file", ret)

        self.model_desc = acl.mdl.create_desc()
        check_ret("acl.mdl.get_desc", acl.mdl.get_desc(self.model_desc, self.model_id))

        self.input_dataset, self.input_data = self.prepare_dataset("input")
        self.output_dataset, self.output_data = self.prepare_dataset("output")

    def prepare_dataset(self, io_type: str):
        if io_type == "input":
            io_num = acl.mdl.get_num_inputs(self.model_desc)
            get_size_by_index = acl.mdl.get_input_size_by_index
        else:
            io_num = acl.mdl.get_num_outputs(self.model_desc)
            get_size_by_index = acl.mdl.get_output_size_by_index

        dataset = acl.mdl.create_dataset()
        dataset_items = []
        for index in range(io_num):
            buffer_size = get_size_by_index(self.model_desc, index)
            buffer = None
            data_buffer = None
            try:
                buffer, ret = acl.rt.malloc(buffer_size, acl.ACL_MEM_MALLOC_HUGE_FIRST)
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

    def forward(self, inputs):
        if len(inputs) != len(self.input_data):
            raise RuntimeError(
                f"Failed to validate input count, expected {len(self.input_data)}, got {len(inputs)}"
            )

        for index, input_array in enumerate(inputs):
            bytes_data = input_array.tobytes()
            bytes_ptr = acl.util.bytes_to_ptr(bytes_data)
            check_ret(
                f"acl.rt.memcpy(input_{index})",
                acl.rt.memcpy(
                    self.input_data[index]["buffer"],
                    self.input_data[index]["size"],
                    bytes_ptr,
                    len(bytes_data),
                    acl.ACL_MEMCPY_HOST_TO_DEVICE,
                ),
            )

        check_ret("acl.mdl.execute", acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset))

        outputs = []
        for index, item in enumerate(self.output_data):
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
                        acl.ACL_MEMCPY_DEVICE_TO_HOST,
                    ),
                )
                output_bytes = acl.util.ptr_to_bytes(host_buffer, item["size"])
            finally:
                check_ret(f"acl.rt.free_host(output_{index})", acl.rt.free_host(host_buffer))

            dims, ret = acl.mdl.get_output_dims(self.model_desc, index)
            check_ret(f"acl.mdl.get_output_dims(output_{index})", ret)
            shape = tuple(dims["dims"][:dims["dimCount"]])
            outputs.append(np.frombuffer(output_bytes, dtype=np.float32).reshape(shape))
        return outputs

    def release(self) -> None:
        for item in self.input_data:
            if item.get("data_buffer") is not None:
                check_ret("acl.destroy_data_buffer(input)", acl.destroy_data_buffer(item["data_buffer"]))
                item["data_buffer"] = None
            if item.get("buffer") is not None:
                check_ret("acl.rt.free(input)", acl.rt.free(item["buffer"]))
                item["buffer"] = None
        self.input_data = []

        for item in self.output_data:
            if item.get("data_buffer") is not None:
                check_ret("acl.destroy_data_buffer(output)", acl.destroy_data_buffer(item["data_buffer"]))
                item["data_buffer"] = None
            if item.get("buffer") is not None:
                check_ret("acl.rt.free(output)", acl.rt.free(item["buffer"]))
                item["buffer"] = None
        self.output_data = []

        if self.input_dataset is not None:
            check_ret("acl.mdl.destroy_dataset(input)", acl.mdl.destroy_dataset(self.input_dataset))
            self.input_dataset = None
        if self.output_dataset is not None:
            check_ret("acl.mdl.destroy_dataset(output)", acl.mdl.destroy_dataset(self.output_dataset))
            self.output_dataset = None
        if self.model_desc is not None:
            check_ret("acl.mdl.destroy_desc", acl.mdl.destroy_desc(self.model_desc))
            self.model_desc = None
        if self.model_id is not None:
            check_ret("acl.mdl.unload", acl.mdl.unload(self.model_id))
            self.model_id = None

        if self.device_set:
            check_ret("acl.rt.reset_device", acl.rt.reset_device(self.device_id))
            self.device_set = False
        if self.acl_initialized:
            check_ret("acl.finalize", acl.finalize())
            self.acl_initialized = False


def parse_args():
    parser = argparse.ArgumentParser(description="Run ACL inference with the offline OM model.")
    parser.add_argument("--model-path", type=Path, default=default_model_path(),
                        help="Offline om file path.")
    parser.add_argument("--device-id", type=int, default=0, help="Target device id.")
    return parser.parse_args()


def main():
    args = parse_args()
    runner = AclModelRunner(args.model_path, args.device_id)
    try:
        runner.init()
        outputs = runner.forward(create_sample_inputs())
        expected = create_expected_output()
        print("[Info] Output[0]:")
        print(outputs[0])
        if not np.allclose(outputs[0], expected):
            raise RuntimeError(
                f"Failed to verify ACL inference result.\nExpected:\n{expected}\nActual:\n{outputs[0]}"
            )
        print("[Success] ACL inference result matches expectation.")
    finally:
        runner.release()


if __name__ == "__main__":
    main()
