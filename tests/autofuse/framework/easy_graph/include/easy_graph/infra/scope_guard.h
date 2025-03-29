/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef H187A4A00_BD91_4B9D_8DD9_3D6C9EA15854
#define H187A4A00_BD91_4B9D_8DD9_3D6C9EA15854

#include "easy_graph/eg.h"

EG_NS_BEGIN

template<typename BEGIN, typename END>
struct ScopeGuard {
  ScopeGuard(BEGIN begin, END end) : begin(begin), end(end) {
    begin();
  }

  ~ScopeGuard() {
    end();
  }

 private:
  BEGIN begin;
  END end;
};

EG_NS_END

#endif
