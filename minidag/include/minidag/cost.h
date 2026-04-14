/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_COST_H_
#define MINIDAG_COST_H_

#include <cstddef>

namespace minidag {

struct NodeCost {
    size_t compute_cycles;
    size_t memory_usage;
    size_t bandwidth_usage;
    float execution_time;
    size_t cube_block_num;
    size_t vec_block_num;

    NodeCost() : compute_cycles(0U),
                 memory_usage(0U),
                 bandwidth_usage(0U),
                 execution_time(0.0F),
                 cube_block_num(0U),
                 vec_block_num(0U) {}

    NodeCost(size_t cycles, size_t mem, size_t bw, float time, size_t cube, size_t vec)
        : compute_cycles(cycles),
          memory_usage(mem),
          bandwidth_usage(bw),
          execution_time(time),
          cube_block_num(cube),
          vec_block_num(vec) {}
};

}  // namespace minidag

#endif  // MINIDAG_COST_H_
