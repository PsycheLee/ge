/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "autofuse_utils.h"
#include <stdexcept>
#include <queue>
#include "autofuse_attrs.h"
#include "utils/graph_utils.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_utils.h"
#include "framework/common/types.h"
#include "utils/node_utils.h"

namespace ge {
int64_t AutofuseUtils::GenUniqueNumber() {
  static int64_t number = 0;
  return number++;
}
}  // namespace ge
