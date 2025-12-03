/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "shape_env_guarder.h"

namespace ge {
ShapeEnvGuarder::ShapeEnvGuarder(ShapeEnvAttr *shape_env_context) : 
                                 origin_context_(GetCurShapeEnvContext()) {
  SetCurShapeEnvContext(shape_env_context);
}
ShapeEnvGuarder::~ShapeEnvGuarder() {
  SetCurShapeEnvContext(origin_context_);
}
}
