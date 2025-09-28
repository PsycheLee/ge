#ifndef __TEST_E2E_LOAD_ABS_STORE_H__
#define __TEST_E2E_LOAD_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadScalarClipStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadScalarClipStore_AfterAutofuse(ge::AscGraph &graph);
#endif
