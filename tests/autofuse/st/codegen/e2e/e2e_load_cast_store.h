#ifndef __TEST_E2E_LOAD_CAST_STORE_H__
#define __TEST_E2E_LOAD_CAST_STORE_H__

#include "ascend_ir.h"

void LoadCastStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadCastStore_AfterInferOutput(ge::AscGraph &graph);
void LoadCastStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadCastStore_AfterScheduler(ge::AscGraph &graph);
void LoadCastStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


