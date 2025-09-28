#ifndef __TEST_E2E_LOAD_UB_SCALAR_ADD_STORE_H__
#define __TEST_E2E_LOAD_UB_SCALAR_ADD_STORE_H__

#include "ascendc_ir.h"

void LoadUbScalarAddStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadUbScalarAddStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadUbScalarAddStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadUbScalarAddStore_AfterScheduler(ge::AscGraph &graph);
void LoadUbScalarAddStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


