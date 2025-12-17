#ifndef __TEST_E2E_LOAD_SUB_STORE_H__
#define __TEST_E2E_LOAD_SUB_STORE_H__
#include "ascendc_ir.h"

void LoadSubStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadSubStore_AfterInferOutput(ge::AscGraph &graph);
void LoadSubStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadSubStore_AfterScheduler(ge::AscGraph &graph);
void LoadSubStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
