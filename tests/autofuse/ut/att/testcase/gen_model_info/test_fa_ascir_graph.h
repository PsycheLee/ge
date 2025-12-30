#ifndef TEST_FA_ASCIR_GRAPH_H_
#define TEST_FA_ASCIR_GRAPH_H_
#include "ascir_ops.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace att {
void FaBeforeAutoFuse(ge::AscGraph &graph);
void FaAfterApiInfo(ge::AscGraph &graph);
void FaAfterScheduler(ge::AscGraph &graph);
void FaAfterQueBufAlloc(ge::AscGraph &graph);

void UnknownGraph(ge::AscGraph &graph);
}
#endif