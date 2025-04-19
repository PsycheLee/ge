#ifndef E2E_RMAX_H
#define E2E_RMAX_H

#include "ascendc_ir.h"

void LoadMultiVectorizeAxisStore_BeforeAutofuse(ge::AscGraph &graph, bool is_f16 = true);
void LoadMultiVectorizeAxisStore_AfterAutofuse(ge::AscGraph &graph, bool is_f16 = true);

#endif

