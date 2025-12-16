#ifndef __TEST_E2E_LOAD_LEAKYRELU_STORE_H__
#define __TEST_E2E_LOAD_LEAKYRELU_STORE_H__

#include "ascendc_ir.h"

void LoadLeakyreluStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadLeakyreluStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadLeakyreluStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadLeakyreluStore_AfterScheduler(ge::AscGraph &graph);
void LoadLeakyreluStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


