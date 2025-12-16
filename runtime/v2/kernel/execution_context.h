/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_5AD24EECC84E4FD18824872F530F1318_H
#define INC_5AD24EECC84E4FD18824872F530F1318_H

#include "memory/npu_memory_allocator.h"

namespace gert {
struct ExecutionContext {
  ExecutionContext(hybrid::NpuMemoryAllocator &allocator) : allcator_(allocator) {
  }
  hybrid::NpuMemoryAllocator &Allocator() {
    return allcator_;
  }
 private:
  hybrid::NpuMemoryAllocator &allcator_;
};
}  // namespace gert

#endif
