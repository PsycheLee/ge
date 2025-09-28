#ifndef E2E_RPROD_H
#define E2E_RPROD_H

#include "ascendc_ir.h"

void LoadRprodStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRprodStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

