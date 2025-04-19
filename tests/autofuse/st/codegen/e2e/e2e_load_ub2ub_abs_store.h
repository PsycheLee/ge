#ifndef __TEST_E2E_LOAD_CAST_STORE_H__
#define __TEST_E2E_LOAD_CAST_STORE_H__

#include "ascendc_ir.h"

void LoadUb2ubAbsStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadUb2ubAbsStore_AfterInferOutput(ge::AscGraph &graph);
void LoadUb2ubAbsStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadUb2ubAbsStore_AfterScheduler(ge::AscGraph &graph);
void LoadUb2ubAbsStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif


