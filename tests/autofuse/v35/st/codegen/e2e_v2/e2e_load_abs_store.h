#ifndef __TEST_E2E_LOAD_ABS_STORE_H__
#define __TEST_E2E_LOAD_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadAbsStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadAbsStore_BeforeAutofuse_DiscreteStore(ge::AscGraph &graph);
void LoadAbsStore_BeforeAutofuse_DiscreteStoreMergeAxis(ge::AscGraph &graph);
void LoadAbsStore_BeforeAutofuse_StoreScalar(ge::AscGraph &graph);
void LoadAbsStore_BeforeAutofuse_StoreEmptyTensor(ge::AscGraph &graph);
void LoadAbsStore_AfterInferOutput(ge::AscGraph &graph);
void LoadAbsStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadAbsStore_AfterScheduler(ge::AscGraph &graph);
void LoadAbsStore_AfterQueBufAlloc(ge::AscGraph &graph);

void LoadAbsStore_AfterScheduler_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph);
void LoadAbsStore_BeforeAutofuse_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph);
void LoadAbsStore_AfterScheduler_z0_SplitTo_z0Bz0b(ge::AscGraph &graph);
void LoadAbsStore_AfterScheduler_DiscreteStoreMergeAxis(ge::AscGraph &graph);
void LoadAbsStore_AfterScheduler_store_scalar(ge::AscGraph &graph);

void LoadAbsStore_AfterScheduler_z0z1z2_splitTo_z0z1TBz0z1Tbz1tz2(ge::AscGraph &graph);
#endif
