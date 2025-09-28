#ifndef __TEST_E2E_LOAD_REMOVEPAD_STORE_H__
#define __TEST_E2E_LOAD_REMOVEPAD_STORE_H__

#include "ascendc_ir.h"

void LoadRemovePadStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type);
void LoadRemovePadStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type);
void LoadRemovePadStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadRemovePadStore_AfterScheduler(ge::AscGraph &graph);
void LoadRemovePadStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


