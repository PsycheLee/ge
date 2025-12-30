#ifndef E2E_LOGICALOR_UB_SCALAR_AND_H
#define E2E_LOGICALOR_UB_SCALAR_AND_H

#include "ascendc_ir.h"

void LoadLogicalOrUbScalarStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadLogicalOrUbScalarStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType data_type);
void LoadLogicalOrUbScalarStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadLogicalOrUbScalarStore_AfterScheduler(ge::AscGraph &graph);
void LoadLogicalOrUbScalarStore_AfterQueBufAlloc(ge::AscGraph &graph);

#endif

