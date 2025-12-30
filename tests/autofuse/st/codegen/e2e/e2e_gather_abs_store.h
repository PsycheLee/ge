#ifndef __TEST_E2E_GATHER_ABS_STORE_H__
#define __TEST_E2E_GATHER_ABS_STORE_H__

#include "ascendc_ir.h"

void GatherAbsStore_AfterQueBufAlloc(ge::AscGraph &graph);
void GatherAbsStore_AfterScheduler_z1z2_splitTo_z1z2TBz1z2Tbz1z2t(ge::AscGraph &graph);
void GatherAbsStore_AfterGetApiInfo(ge::AscGraph &graph);
void GatherAbsStore_AfterInferOutput(ge::AscGraph &graph);
void GatherAbsStore_BeforeAutofuse(ge::AscGraph &graph);

#endif