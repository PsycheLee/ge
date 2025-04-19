#ifndef __TEST_E2E_DISCRETE_LOAD_H__
#define __TEST_E2E_DISCRETE_LOAD_H__

#include "ascendc_ir.h"

void LoadAbsStore_BeforeAutofuse_DiscreteLoad(ge::AscGraph &graph);
void LoadAbsStore_AfterInferOutput_DiscreteLoad(ge::AscGraph &graph);
void LoadAbsStore_AfterGetApiInfo_DiscreteLoad(ge::AscGraph &graph);
void LoadAbsStore_AfterScheduler_z0_SplitTo_z0TBz0Tb(ge::AscGraph &graph);
void LoadAbsStore_AfterQueBufAlloc_DiscreteLoad(ge::AscGraph &graph);
#endif
