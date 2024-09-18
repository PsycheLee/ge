/* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <string.h>
#include "securec.h"
#include "dump_config.h"
#include "parse_dbg_file.h"
#include "tlv_parse.h"
#include "parse_json_file.h"
#include "dump_thread_manager.h"
#include "runtime/rt_model.h"
#include "runtime/mem.h"
#include "framework/executor_c/ge_log.h"
#include "external/ge/ge_error_codes.h"
#include "dump.h"
Status DbgDumpInit(const char *cfg) {
  Status ret = DumpConfigInit(cfg);
  if (ret != SUCCESS) {
    FreeDumpConfigRes();
    GELOGI("get dump config file failed, result = %u", ret);
    return SUCCESS;
  }
  if (GetDumpEnableFlag()) {
    ret = InitDumpThread();
    if (ret != SUCCESS) {
      FreeDumpConfigRes();
      return ret;
    }
  }
  GELOGI("dbg dump init success");
  return SUCCESS;
}

void *DbgCreateModelHandle(void) {
  if (!GetDumpEnableFlag()) {
    return NULL;
  }
  ModelDbgHandle *dbgHandle = (ModelDbgHandle *)mmMalloc(sizeof(ModelDbgHandle));
  if (dbgHandle == NULL) {
    return NULL;
  }
  memset_s(dbgHandle, sizeof(ModelDbgHandle), 0, sizeof(ModelDbgHandle));
  return (void *)dbgHandle;
}

static void DbgFreeResource(ModelDbgHandle *modelDbgHandle) {
  if (modelDbgHandle->aicpuDumpInfo != NULL) {
    (void)mmFree(modelDbgHandle->aicpuDumpInfo);
    modelDbgHandle->aicpuDumpInfo = NULL;
    modelDbgHandle->aicpuDumpInfoLen = 0UL;
  }
  if (modelDbgHandle->dumpFileContent != NULL) {
    mmFree(modelDbgHandle->dumpFileContent);
    modelDbgHandle->dumpFileContent = NULL;
    modelDbgHandle->dumpFileLen = 0UL;
    modelDbgHandle->offset = 0UL;
  }
  if (modelDbgHandle->modelName != NULL) {
    mmFree(modelDbgHandle->modelName);
    modelDbgHandle->modelName = NULL;
  }
  mmFree(modelDbgHandle);
}

Status DbgDumpPreProcess(rtMdlLoad_t *mdlLoad, size_t taskDescSize, char *dbgFilePath, void *dbgHandle) {
  if (!GetDumpEnableFlag()) {
    return SUCCESS;
  }
  if ((dbgHandle == NULL) || (dbgFilePath == NULL)) {
    return ACL_ERROR_GE_MEMORY_ALLOCATION;
  }
  ModelDbgHandle *modelDbgHandle = (ModelDbgHandle *)dbgHandle;
  modelDbgHandle->taskDescBaseAddr = mdlLoad->taskDescBaseAddr;
  modelDbgHandle->totalTaskNum = mdlLoad->totalTaskNum;
  modelDbgHandle->taskDescSize = taskDescSize;
  uint32_t pathLen = strlen(dbgFilePath);
  uint32_t dbgLen = strlen(".dbg");
  uint32_t totalLen = pathLen + dbgLen;
  char *dbgFileNamePath  = (char *)mmMalloc(totalLen + 1);
  if (dbgFileNamePath == NULL) {
    return ACL_ERROR_GE_MEMORY_ALLOCATION;
  }
  errno_t pathRet = memcpy_s(dbgFileNamePath, pathLen, dbgFilePath, pathLen);
  errno_t dbgRet = strcpy_s(dbgFileNamePath + pathLen, dbgLen + 1, ".dbg");
  bool result = ((pathRet != EOK) || (dbgRet != EOK));
  if (result) {
    mmFree(dbgFileNamePath);
    return ACL_ERROR_GE_MEMORY_OPERATE_FAILED;
  }
  uint8_t *dumpFileContent = ParseDbgFile(dbgFileNamePath, modelDbgHandle);
  mmFree(dbgFileNamePath);
  dbgFileNamePath = NULL;
  if (dumpFileContent == NULL) {
    return ACL_ERROR_GE_INTERNAL_ERROR;
  }
  Status ret = ParseDbgHead(modelDbgHandle);
  if (ret != SUCCESS) {
    return ret;
  }
  uint32_t dumpStatus = GetDumpStatus();
  if (dumpStatus == DUMP_NORMAL_ENABLE) {
    ret = ParseDbgTlv(modelDbgHandle);
  }
  if (dumpStatus == DUMP_DEBUG_ENABLE) {
    mdlLoad->overflow_en = 1;
  }
  return ret;
}

Status DbgDumpPostProcess(uint32_t modelId, uint64_t *stepIdAddr, void *dbgHandle) {
  if (!GetDumpEnableFlag()) {
    return SUCCESS;
  }
  if (dbgHandle == NULL) {
    return ACL_ERROR_GE_MEMORY_ALLOCATION;
  }
  ModelDbgHandle *modelDbgHandle = (ModelDbgHandle *)dbgHandle;
  modelDbgHandle->modelId = modelId;
  modelDbgHandle->stepIdAddr = stepIdAddr;

  uint32_t dumpStatus = GetDumpStatus();
  if (dumpStatus == DUMP_NORMAL_ENABLE) {
    if (modelDbgHandle->cfgMatchedCount == 0) {
      GELOGI("modelName or opName is not matched .the load dump info not need to be sent.");
      return SUCCESS;
    }
  }
  Status ret = SendLoadInfoToAicpu(modelDbgHandle);
  if (ret != SUCCESS) {
    return ret;
  }
  modelDbgHandle->isSendFlag = true;
  return SUCCESS;
}

void DbgStepIdCounterPlus(void *dbgHandle) {
  if (!GetDumpEnableFlag()) {
    return;
  }
  if (dbgHandle == NULL) {
    return;
  }
  ModelDbgHandle *modelDbgHandle = (ModelDbgHandle *)dbgHandle;
  if (!modelDbgHandle->isSendFlag) {
    GELOGI("not sent dump info, stepId not need plus plus.");
    return;
  }
  (*modelDbgHandle->stepIdAddr)++;
  return;
}

void DbgFreeLoadDumpInfo(void *dbgHandle) {
  if (!GetDumpEnableFlag()) {
    return;
  }
  if (dbgHandle == NULL) {
    return;
  }
  ModelDbgHandle *modelDbgHandle = (ModelDbgHandle *)dbgHandle;
  if (modelDbgHandle->isSendFlag) {
    (void)SendUnLoadInfoToAicpu(modelDbgHandle);
  }
  DbgFreeResource(modelDbgHandle);
  return;
}

Status DbgDumpDeInit(void) {
  if (!GetDumpEnableFlag()) {
    return SUCCESS;
  }
  SetDumpEnableFlag(false);
  StopDumpThread();
  rtError_t rtRet = rtDumpDeInit();
  DeInitDumpThread();
  FreeDumpConfigRes();
  GELOGI("dbg dump deinit success");
  return (Status)rtRet;
}