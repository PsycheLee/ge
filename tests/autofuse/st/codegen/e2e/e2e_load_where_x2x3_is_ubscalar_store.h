#ifndef __TEST_E2E_LOAD_ABS_STORE_H__
#define __TEST_E2E_LOAD_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadWhere2x3IsUbscalarStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadWhere2x3IsUbscalarStore_AfterInferOutput(ge::AscGraph &graph, ge::DataType data_type);
void LoadWhere2x3IsUbscalarStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadWhere2x3IsUbscalarStore_AfterScheduler(ge::AscGraph &graph, bool align_last_axis);
void LoadWhere2x3IsUbscalarStore_AfterQueBufAlloc(ge::AscGraph &graph);
#endif
