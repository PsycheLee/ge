#ifndef E2E_RMAX_H
#define E2E_RMAX_H

#include "ascendc_ir.h"

void LoadRmaxStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRmaxStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

