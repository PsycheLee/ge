#ifndef __TEST_E2E_LOAD_SCALAR_SUB_STORE_H__
#define __TEST_E2E_LOAD_SCALAR_SUB_STORE_H__

#include "ascendc_ir.h"

void LoadScalarSubStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadScalarSubStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadScalarSubStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadScalarSubStore_AfterScheduler(ge::AscGraph &graph);
void LoadScalarSubStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


