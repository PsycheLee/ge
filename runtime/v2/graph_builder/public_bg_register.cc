/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "exe_graph/lowering/generate_exe_graph.h"
#include "bg_infer_shape.h"
#include "bg_memory.h"
namespace gert {
namespace bg {
class PublicBgRegister {
 public:
  PublicBgRegister() {
    // InferStorageShapeWithoutGlobalData待废弃，等待HCCL适配InferStorageShape后移除
    GenerateExeGraph::AddBuilderImplement({InferStorageShapeWithoutGlobalData, AllocOutputMemory, CalcTensorSize, InferStorageShape});
  }
};

static PublicBgRegister g_generator_register;
}  // namespace bg
}  // namespace gert
