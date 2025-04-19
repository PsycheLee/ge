#ifndef E2E_MAX_MIN_H
#define E2E_MAX_MIN_H

#include "ascendc_ir.h"

void LoadMaxMinStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadMaxMinStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

