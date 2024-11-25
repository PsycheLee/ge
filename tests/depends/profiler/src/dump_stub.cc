/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include "adx_datadump_server.h"
#include "adump_api.h"
#include "dump_stub.h"

namespace ge {
DumpStub &DumpStub::GetInstance() {
  static DumpStub dump_stub;
  return dump_stub;
}
}

int AdxDataDumpServerUnInit() { return 0; }

int AdxDataDumpServerInit() { return 0; }

namespace Adx {
void *AdumpGetSizeInfoAddr(uint32_t space, uint32_t &atomicIndex) {
  (void)space;
  return ge::DumpStub::GetInstance().Get(space, atomicIndex);
}

int32_t AdumpSetDumpConfig(DumpType dumpType, const DumpConfig &dumpConfig) {
  (void) dumpType;
  (void) dumpConfig;
  return 0;
}
void AdumpPrintWorkSpace(const void *work_addr, const size_t work_size, rtStream_t stream, const char *opType) {
  (void) work_addr;
  (void) work_size;
  (void) stream;
  (void) opType;
  return;
}

void *AdumpGetDFXInfoAddrForStatic(uint32_t space, uint64_t &atomicIndex) {
  (void)space;
  return ge::DumpStub::GetInstance().GetStatic(space, atomicIndex);
}

void *AdumpGetDFXInfoAddrForDynamic(uint32_t space, uint64_t &atomicIndex) {
  (void)space;
  return ge::DumpStub::GetInstance().GetDynamic(space, atomicIndex);
}

 bool AdumpIsDumpEnable(DumpType dumpType) {
   (void)dumpType;
   return true;
 }

 bool AdumpIsDumpEnable(DumpType dumpType, uint64_t &dumpSwitch) {
   (void)dumpType;
   dumpSwitch = 0x4;
   return true;
 }

}

