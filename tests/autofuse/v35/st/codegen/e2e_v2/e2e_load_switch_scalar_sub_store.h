#ifndef __TEST_E2E_LOAD_SWITCH_SCALAR_SUB_STORE_H__
#define __TEST_E2E_LOAD_SWITCH_SCALAR_SUB_STORE_H__

#include "ascendc_ir.h"

void LoadSwitchScalarSubStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadSwitchScalarSubStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadSwitchScalarSubStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadSwitchScalarSubStore_AfterScheduler(ge::AscGraph &graph);
void LoadSwitchScalarSubStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


