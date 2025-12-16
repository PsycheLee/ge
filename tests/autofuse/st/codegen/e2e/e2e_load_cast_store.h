#ifndef __TEST_E2E_LOAD_CAST_STORE_H__
#define __TEST_E2E_LOAD_CAST_STORE_H__

#include "ascendc_ir.h"

void LoadCastStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadCastStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadCastStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadCastStore_AfterScheduler(ge::AscGraph &graph);
void LoadCastStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


