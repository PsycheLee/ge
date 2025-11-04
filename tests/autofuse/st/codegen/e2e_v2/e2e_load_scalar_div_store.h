#ifndef __TEST_E2E_LOAD_SCALAR_DIV_STORE_H__
#define __TEST_E2E_LOAD_SCALAR_DIV_STORE_H__

#include "ascendc_ir.h"

void LoadScalarDivStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadScalarDivStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadScalarDivStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadScalarDivStore_AfterScheduler(ge::AscGraph &graph);
void LoadScalarDivStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


