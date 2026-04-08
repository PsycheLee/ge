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
import acl
import numpy as np

from common import create_sample_inputs, default_model_file

ACL_SUCCESS = 0
ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
DEVICE_ID = 0


def check_ret(name: str, ret: int) -> None:
    if ret != ACL_SUCCESS:
        raise RuntimeError("{} failed ret={}".format(name, ret))


class AclModelRunner:
    def __init__(self) -> None:
        self.model_path = default_model_file() + ".om"
        self.device_id = DEVICE_ID
        self.model_id = None
        self.model_desc = None
        self.input_dataset = None
        self.output_dataset = None
        self.input_data = []
        self.output_data = []

    def init(self) -> None:
        print("[Info] 初始化运行环境及数据")
        # 初始化 acl
        check_ret("acl.init", acl.init())
        # 指定运行的 Device
        check_ret("acl.rt.set_device", acl.rt.set_device(self.device_id))
        # 从文件加载离线模型数据
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        check_ret("acl.mdl.load_from_file", ret)
        # 创建aclmdlDesc类型的数据
        self.model_desc = acl.mdl.create_desc()
        check_ret("acl.mdl.get_desc", acl.mdl.get_desc(self.model_desc, self.model_id))

        self.input_dataset, self.input_data = self.prepare_dataset("input")
        self.output_dataset, self.output_data = self.prepare_dataset("output")

    def prepare_dataset(self, io_type: str):
        if io_type == "input":
            # 根据aclmdlDesc类型的数据，获取模型的输入个数
            io_num = acl.mdl.get_num_inputs(self.model_desc)
            # 根据aclmdlDesc类型的数据，获取指定输入的大小，单位为Byte
            get_size_by_index = acl.mdl.get_input_size_by_index
        else:
            # 根据aclmdlDesc类型的数据，获取模型的输出个数
            io_num = acl.mdl.get_num_outputs(self.model_desc)
            # 根据aclmdlDesc类型的数据，获取指定输出的大小，单位为Byte
            get_size_by_index = acl.mdl.get_output_size_by_index

        # 创建aclmdlDataset类型的数据
        dataset = acl.mdl.create_dataset()
        dataset_items = []
        # 循环为每个输入/输出申请内存，并将每个输入/输出添加到aclmdlDataset类型的数据中
        for index in range(io_num):
            buffer_size = get_size_by_index(self.model_desc, index)
            # 申请内存
            buffer, ret = acl.rt.malloc(buffer_size, ACL_MEM_MALLOC_NORMAL_ONLY)
            check_ret(f"acl.rt.malloc({io_type})", ret)
            data_buffer = acl.create_data_buffer(buffer, buffer_size)
            _, ret = acl.mdl.add_dataset_buffer(dataset, data_buffer)
            check_ret(f"acl.mdl.add_dataset_buffer({io_type})", ret)
            dataset_items.append({"buffer": buffer, "size": buffer_size})
        return dataset, dataset_items

    def forward(self, inputs):
        print("[Info] 执行模型推理")
        for index, input_array in enumerate(inputs):
            bytes_data = input_array.tobytes()
            bytes_ptr = acl.util.bytes_to_ptr(bytes_data)
            # 将数据从Host传输到Device。
            check_ret(
                f"acl.rt.memcpy(input_{index})",
                acl.rt.memcpy(
                    self.input_data[index]["buffer"],
                    self.input_data[index]["size"],
                    bytes_ptr,
                    len(bytes_data),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
            )
        # 执行模型推理。
        check_ret("acl.mdl.execute", acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset))

        # 处理模型推理的输出数据
        outputs = []
        for index, item in enumerate(self.output_data):
            host_buffer, ret = acl.rt.malloc_host(item["size"])
            check_ret(f"acl.rt.malloc_host(output_{index})", ret)
            try:
                # 将推理输出数据从Device传输到Host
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

            dims, ret = acl.mdl.get_output_dims(self.model_desc, index)
            check_ret(f"acl.mdl.get_output_dims(output_{index})", ret)
            shape = tuple(dims["dims"][:dims["dimCount"]])
            outputs.append(np.frombuffer(output_bytes, dtype=np.float32).reshape(shape))
        return outputs

    def release(self) -> None:
        print("[Info] 释放所有资源")
        # 释放模型推理的输入、输出资源。
        for dataset in [self.input_dataset, self.output_dataset]:
            if not dataset:
                continue
            # 获取data buffer的个数并逐一释放
            num = acl.mdl.get_dataset_num_buffers(dataset)
            for i in range(num):
                data_buf = acl.mdl.get_dataset_buffer(dataset, i)
                if data_buf:
                    data = acl.get_data_buffer_addr(data_buf)
                    check_ret("acl.rt.free", acl.rt.free(data))
                    check_ret("acl.destroy_data_buffer", acl.destroy_data_buffer(data_buf))
            check_ret("acl.mdl.destroy_dataset", acl.mdl.destroy_dataset(dataset))

        if self.model_desc is not None:
            check_ret("acl.mdl.destroy_desc", acl.mdl.destroy_desc(self.model_desc))
        if self.model_id is not None:
            check_ret("acl.mdl.unload", acl.mdl.unload(self.model_id))

        acl.rt.reset_device(self.device_id)
        acl.finalize()


def main():
    runner = AclModelRunner()
    try:
        runner.init()
        outputs = runner.forward(create_sample_inputs())
        print("[Info] Output:")
        for i, output in enumerate(outputs):
            print(f"Output[{i}]: {output}")
    finally:
        runner.release()


if __name__ == "__main__":
    main()
