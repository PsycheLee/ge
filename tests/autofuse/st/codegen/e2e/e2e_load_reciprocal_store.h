#ifndef __TEST_E2E_LOAD_RECIPROCAL_STORE_H__
#define __TEST_E2E_LOAD_RECIPROCAL_STORE_H__

#include "ascendc_ir.h"

void LoadReciprocalStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadReciprocalStore_AfterInferOutput(ge::AscGraph &graph);
void LoadReciprocalStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadReciprocalStore_AfterQueBufAlloc(ge::AscGraph &graph);

void LoadReciprocalStore_AfterScheduler_z0z1z2_splitTo_z0z1TBz0z1Tbz1tz2(ge::AscGraph &graph);
#endif
