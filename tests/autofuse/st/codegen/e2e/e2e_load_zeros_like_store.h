#ifndef __TEST_E2E_LOAD_ZEROSLIKE_STORE_H__
#define __TEST_E2E_LOAD_ZEROSLIKE_STORE_H__

#include "ascendc_ir.h"

void LoadZerosLikeStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadZerosLikeStore_AfterInferOutput(ge::AscGraph &graph);
void LoadZerosLikeStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadZerosLikeStore_AfterScheduler(ge::AscGraph &graph);
void LoadZerosLikeStore_AfterQueBufAlloc(ge::AscGraph &graph);

void LoadZerosLikeStore_AfterScheduler_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph);
void LoadZerosLikeStore_BeforeAutofuse_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph);

void LoadZerosLikeStore_AfterScheduler_z0z1z2_splitTo_z0z1TBz0z1Tbz1tz2(ge::AscGraph &graph);
#endif
