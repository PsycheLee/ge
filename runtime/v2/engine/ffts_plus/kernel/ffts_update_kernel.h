/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_KERNEL_FFTS_PLUS_UPDATE_KERNEL_H_
#define AIR_CXX_RUNTIME_V2_KERNEL_FFTS_PLUS_UPDATE_KERNEL_H_
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "runtime/rt_ffts_plus_define.h"
#include "runtime/rt_ffts_plus.h"
#include "runtime/mem.h"
#include "kernel/kernel_log.h"
#include "kernel/memory/mem_block.h"
#include "kernel/memory/ffts_mem_allocator.h"
#include "engine/aicore/fe_rt2_common.h"
namespace gert {
namespace kernel {
enum class H2DInKey {
  STREAM_ID = 0,
  DEV_ADDR = 1,
  HOST_ADDR = 2,
  MEM_GUARD = 3,
  LAUNCH_FLAG = 4,
  RESERVED
};

enum class SkipCtxKey {
  SKIP_HOLDER = 0,
  TASK_INFO = 1,
  THREAD_DIM = 2,
  CTX_IDS = 3,
  RESERVED
};

}
}
#endif  // AIR_CXX_RUNTIME_V2_KERNEL_FFTS_PLUS_UPDATE_KERNEL_H_
