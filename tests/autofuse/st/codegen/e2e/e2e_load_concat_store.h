#ifndef AUTOFUSE_E2E_LOAD_CONCAT_STORE_H
#define AUTOFUSE_E2E_LOAD_CONCAT_STORE_H
#include "ascendc_ir.h"

void LoadConcatStore_BeforeAutofuse(ge::AscGraph &graph);
void LoadConcatStore_AfterInferOutput(ge::AscGraph &graph);
void LoadConcatStore_AfterGetApiInfo(ge::AscGraph &graph);
void LoadConcatStore_AfterScheduler(ge::AscGraph &graph, int32_t alignment = -1);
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

void LoadConcatStore_SmallTailBeforeAutofuse(ge::AscGraph &graph,
                                             ge::DataType data_type = ge::DT_FLOAT,
                                             const std::vector<int64_t> &concat_dim_sizes = {1, 2});
void LoadConcatStore_SmallTailAfterInferOutput(ge::AscGraph &graph);
void LoadConcatStore_SmallTailAfterGetApiInfo(ge::AscGraph &graph);
void LoadConcatStore_SmallTailAfterScheduler(ge::AscGraph &graph, int32_t alignment = 8);
void LoadConcatStore_SmallTailAfterQueBufAlloc(ge::AscGraph &graph);
#endif
