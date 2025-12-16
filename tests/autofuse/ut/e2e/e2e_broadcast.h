#ifndef __E2E_BROADCAST_H__
#define __E2E_BROADCAST_H__

#include "ascendc_ir.h"

void LoadBroadcastStore_BeforeAutofuse(ge::AscGraph &graph, int broad_axis, ge::DataType data_type);
void LoadBroadcastStore_AfterAutofuse(ge::AscGraph &graph, int broad_axis, ge::DataType data_type);
void ConstructGraph(ge::AscGraph& graph, std::vector<ge::AscGraph> &impl_graphs);
void ConstructMultiAxisGraph(ge::AscGraph& graph, std::vector<ge::AscGraph> &impl_graphs, std::vector<bool> is_broadcast_axis, std::string kenrel_name);

#endif
