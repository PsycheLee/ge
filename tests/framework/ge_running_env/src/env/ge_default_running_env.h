/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_5D044B8760CB41ABA108AE2E37E8EBDE
#define INC_5D044B8760CB41ABA108AE2E37E8EBDE

#include "ge_running_env/fake_ns.h"

FAKE_NS_BEGIN

struct GeRunningEnvFaker;

struct GeDefaultRunningEnv {
  static void InstallTo(GeRunningEnvFaker&);
};

FAKE_NS_END

#endif
