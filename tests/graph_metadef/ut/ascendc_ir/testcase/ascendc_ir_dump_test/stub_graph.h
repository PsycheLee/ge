#ifndef STUB_GRAPH_H_
#define STUB_GRAPH_H_
#include "ascir_ops.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace ge {
void FaBeforeAutoFuse(ge::AscGraph &graph);
void FaAfterScheduler(ge::AscGraph &graph);
void FaAfterQueBufAlloc(ge::AscGraph &graph);
void CreatConcatAscGraph(ge::AscGraph &graph);
} // namespace ge
#endif