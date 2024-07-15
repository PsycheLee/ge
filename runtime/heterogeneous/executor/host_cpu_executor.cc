/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "executor/engine_daemon.h"

int main(int argc, char_t *argv[]) {
  ge::EngineDaemon daemon(true);
  if (daemon.InitializeWithArgs(argc, argv) != ge::SUCCESS) {
    return 1;
  }

  auto ret = daemon.LoopEvents();
  daemon.Finalize();
  if (ret != ge::SUCCESS) {
    return 1;
  }

  return 0;
}
