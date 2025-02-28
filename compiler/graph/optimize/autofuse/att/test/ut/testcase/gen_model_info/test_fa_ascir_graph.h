#ifndef TEST_FA_ASCIR_GRAPH_H_
#define TEST_FA_ASCIR_GRAPH_H_
#include "ascir_ops.h"
#include "ascend_ir/ascend_ir_core/ascend_ir.h"

namespace att {
void FaBeforeAutoFuse(ge::AscGraph &graph);
void FaAfterApiInfo(ge::AscGraph &graph);
void FaAfterScheduler(ge::AscGraph &graph);
void FaAfterQueBufAlloc(ge::AscGraph &graph);

void UnknownGraph(ge::AscGraph &graph);
}
#endif