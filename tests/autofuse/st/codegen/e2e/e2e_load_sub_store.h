#ifndef AUTOFUSE_E2E_LOAD_SUB_STORE_H
#define AUTOFUSE_E2E_LOAD_SUB_STORE_H
#include "ascendc_ir.h"

void LoadSubStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadSubStore_AfterInferOutput(ge::AscGraph &graph);
void LoadSubStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadSubStore_AfterScheduler(ge::AscGraph &graph);
void LoadSubStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
