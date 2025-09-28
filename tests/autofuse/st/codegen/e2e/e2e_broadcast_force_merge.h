#ifndef __E2E_BROADCAST_FORCE_MERGE_H__
#define __E2E_BROADCAST_FORCE_MERGE_H__

#include "ascendc_ir.h"

void BroadcastLoadStore_BeforeAutofuse(ge::AscGraph &graph);
void BroadcastLoadStore_AfterInferOutput(ge::AscGraph &graph);
void BroadcastLoadStore_AfterGetApiInfo(ge::AscGraph &graph);
void BroadcastLoadStore_AfterQueBufAlloc(ge::AscGraph &graph);

void BroadcastLoadStore_AfterScheduler_z1_SplitTo_z0z1TBz0z1Tbz1t(ge::AscGraph &graph);

#endif
