#ifndef __TEST_E2E_LOAD_ABS_STORE_H__
#define __TEST_E2E_LOAD_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadErfStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadErfStore_AfterInferOutput(ge::AscGraph &graph);
void LoadErfStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadErfStore_AfterScheduler(ge::AscGraph &graph);
void LoadErfStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
