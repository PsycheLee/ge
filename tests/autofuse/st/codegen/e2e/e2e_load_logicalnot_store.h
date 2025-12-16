#ifndef E2E_LOGICALNOT_AND_H
#define E2E_LOGICALNOT_AND_H

#include "ascendc_ir.h"

void LoadLogicalNotStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType in_data_type, ge::DataType out_data_type);
void LoadLogicalNotStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType data_type, ge::DataType out_data_type);
void LoadLogicalNotStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadLogicalNotStore_AfterScheduler(ge::AscGraph &graph);
void LoadLogicalNotStore_AfterQueBufAlloc(ge::AscGraph &graph);

#endif

