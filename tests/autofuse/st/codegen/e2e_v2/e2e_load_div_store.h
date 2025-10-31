#ifndef __TEST_E2E_LOAD_DIV_STORE_H__
#define __TEST_E2E_LOAD_DIV_STORE_H__
#include "ascendc_ir.h"

void LoadDivStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadDivStore_AfterInferOutput(ge::AscGraph &graph);
void LoadDivStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadDivStore_AfterScheduler(ge::AscGraph &graph);
void LoadDivStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
