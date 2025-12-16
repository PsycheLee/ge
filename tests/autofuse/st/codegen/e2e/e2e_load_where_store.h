#ifndef __TEST_E2E_LOAD_ABS_STORE_H__
#define __TEST_E2E_LOAD_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadWhereStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadWhereStore_AfterInferOutput(ge::AscGraph &graph);
void LoadWhereStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadWhereStore_AfterScheduler(ge::AscGraph &graph);
void LoadWhereStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
