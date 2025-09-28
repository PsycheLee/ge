/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef HE4984335_C586_4533_A056_27F9F996DF50
#define HE4984335_C586_4533_A056_27F9F996DF50

#include "easy_graph/infra/status.h"
#include "easy_graph/infra/keywords.h"

EG_NS_BEGIN

struct Graph;
struct LayoutOption;

INTERFACE(LayoutExecutor) {
  ABSTRACT(Status Layout(const Graph &, const LayoutOption *));
};

EG_NS_END

#endif
