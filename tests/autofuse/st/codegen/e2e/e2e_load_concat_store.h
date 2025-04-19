#ifndef AUTOFUSE_E2E_LOAD_CONCAT_STORE_H
#define AUTOFUSE_E2E_LOAD_CONCAT_STORE_H
#include "ascendc_ir.h"

void LoadConcatStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadConcatStore_AfterInferOutput(ge::AscGraph &graph);
void LoadConcatStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadConcatStore_AfterScheduler(ge::AscGraph &graph);
void LoadConcatStore_AfterQueBufAlloc(ge::AscGraph &graph);
void LoadConcatStore_BeforeAutofuseConcatInterAxis(ge::AscGraph &graph);
void LoadConcatStore_AfterSchedulerConcatInterAxis(ge::AscGraph &graph);
void LoadConcatStore_BeforeAutofuse3dLastAxis(ge::AscGraph &graph);
void LoadConcatStore_AfterScheduler3dLastAxis(ge::AscGraph &graph);
void LoadConcatStore_BeforeAutofuse7Inputs(ge::AscGraph &graph);
void LoadConcatStore_AfterInferOutput7Inputs(ge::AscGraph &graph);
void LoadConcatStore_AfterGetApiInfo7Inputs(ge::AscGraph &graph);
void LoadConcatStore_AfterScheduler7Inputs(ge::AscGraph &graph);
void LoadConcatStore_AfterQueBufAlloc7Inputs(ge::AscGraph &graph);
#endif
