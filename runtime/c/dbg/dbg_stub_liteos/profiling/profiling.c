/* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "profiling.h"

bool DbgGetprofEnable() {
  return false;
}

Status DbgProfInit(const char *cfg) {
  (void)cfg;
  return SUCCESS;
}

Status DbgProfReportDataProcess(uint32_t modelId, char *om) {
  (void)modelId;
  (void)om;
  return SUCCESS;
}

Status DbgProfDeInit(void) {
  return SUCCESS;
}

Status DbgNotifySetDevice(uint32_t chipId, uint32_t deviceId) {
  (void)chipId;
  (void)deviceId;
  return SUCCESS;
}
