#ifndef __TEST_E2E_LOAD_UB_SCALAR_DIV_STORE_H__
#define __TEST_E2E_LOAD_UB_SCALAR_DIV_STORE_H__

#include "ascendc_ir.h"

void LoadUbScalarDivStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadUbScalarDivStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadUbScalarDivStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadUbScalarDivStore_AfterScheduler(ge::AscGraph &graph);
void LoadUbScalarDivStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


