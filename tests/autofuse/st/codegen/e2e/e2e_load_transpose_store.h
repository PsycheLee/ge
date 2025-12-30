#ifndef __TEST_E2E_LOAD_TRANSPOSE_STORE_H__
#define __TEST_E2E_LOAD_TRANSPOSE_STORE_H__

#include "ascendc_ir.h"

void LoadTransposeStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadTransposeStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadTransposeStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadTransposeStore_AfterScheduler(ge::AscGraph &graph);
void LoadTransposeStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


