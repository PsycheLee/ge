#ifndef __TEST_E2E_LOAD_ISFINITE_STORE_H__
#define __TEST_E2E_LOAD_ISFINITE_STORE_H__

#include "ascendc_ir.h"

void LoadIsFiniteStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadIsFiniteStore_AfterInferOutput(ge::AscGraph &graph);
void LoadIsFiniteStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadIsFiniteStore_AfterQueBufAlloc(ge::AscGraph &graph);
void LoadIsFiniteStore_AfterScheduler(ge::AscGraph &graph);
#endif
