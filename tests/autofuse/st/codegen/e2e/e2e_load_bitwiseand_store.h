#ifndef E2E_BITWISE_AND_H
#define E2E_BITWISE_AND_H

#include "ascendc_ir.h"

void LoadBitwiseAndStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadBitwiseAndStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

