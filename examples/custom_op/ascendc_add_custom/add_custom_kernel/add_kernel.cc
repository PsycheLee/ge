/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_kernel.h"
#include "utils/kernel_util.h"

// 定义Block Size（与原Triton的BLOCK_SIZE_VALUE保持一致）
#define BLOCK_SIZE 1024

// Ascend C核函数：Element-Wise Add
__aicpu_kernel void AddKernel(
    const float *x_ptr,  // 输入x指针
    const float *y_ptr,  // 输入y指针
    float *output_ptr,   // 输出指针
    int64_t n_elements   // 总元素数
) {
    // 1. 获取当前核函数调度的Tile ID（对应Triton的pid）
    int64_t tile_id = __aicpu_get_tile_id();
    // 2. 计算当前Tile处理的元素起始位置
    int64_t block_start = tile_id * BLOCK_SIZE;
    // 3. 计算当前Tile处理的元素结束位置（防止越界）
    int64_t block_end = min(block_start + BLOCK_SIZE, n_elements);

    // 4. 逐元素计算x + y
    for (int64_t i = block_start; i < block_end; ++i) {
        output_ptr[i] = x_ptr[i] + y_ptr[i];
    }
}

// 算子注册（Ascend C标准流程）
#ifdef __cplusplus
extern "C" {
#endif

    __aicpu_global_exec void AddKernelLauncher(
        const void *x, const void *y, void *output, int64_t n_elements) {
        // 调度核函数：按BLOCK_SIZE分Tile，覆盖所有元素
        int64_t tile_num = (n_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        __aicpu_kernel_launch(AddKernel, tile_num)(
            reinterpret_cast<const float *>(x),
            reinterpret_cast<const float *>(y),
            reinterpret_cast<float *>(output),
            n_elements
        );
    }

#ifdef __cplusplus
}
#endif
