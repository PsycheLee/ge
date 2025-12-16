#ifndef E2E_RMEAN_H
#define E2E_RMEAN_H

#include "ascendc_ir.h"

void LoadRmeanStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRmeanStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

