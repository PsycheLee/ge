/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */
#ifndef UTIL_ATT_UTILS_H_
#define UTIL_ATT_UTILS_H_

#include "ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "asc_graph_utils.h"
#include "ascir_ops_utils.h"
namespace att {
class AttUtils {
 public:
  static bool IsLoadNode(ge::AscNode *node);
  static bool IsStoreNode(ge::AscNode *node);
  static bool IsLoadStoreNode(ge::AscNode *node);
};
}
#endif // UTIL_ATT_UTILS_H_
