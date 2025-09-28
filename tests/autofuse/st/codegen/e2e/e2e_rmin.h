#ifndef E2E_RMIN_H
#define E2E_RMIN_H

#include "ascendc_ir.h"

void LoadRminStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRminStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

