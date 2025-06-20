#ifndef __E2E_LOAD_GATHER_ABS_STORE_H__
#define __E2E_LOAD_GATHER_ABS_STORE_H__

#include "ascendc_ir.h"

void LoadGatherAbsStore_BeforeAutofuse(ge::AscGraph &graph, int64_t gather_axis, ge::DataType data_type);
void LoadGather_BT_T_AbsStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadGather_T_BT_AbsStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadGather_B_T_AbsStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadGather_BT_AbsStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadGather_FirstAxis_B_T_AbsStore_BeforeAutofuse(ge::AscGraph &graph, int64_t gather_axis, ge::DataType data_type);
void LoadGather_FirstAxis_B_T_AbsStore_AfterAutofuse(ge::AscGraph& graph, ge::DataType data_type);

#endif
