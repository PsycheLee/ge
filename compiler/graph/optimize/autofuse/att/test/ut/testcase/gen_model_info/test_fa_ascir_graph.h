#ifndef TEST_FA_ASCIR_GRAPH_H_
#define TEST_FA_ASCIR_GRAPH_H_
#include "ascir_ops.h"
#include "ascir_utils.h"

namespace att {
void FaBeforeAutoFuse(ascir::Graph &graph);
void FaAfterApiInfo(ascir::Graph &graph);
void FaAfterScheduler(ascir::Graph &graph);
void FaAfterQueBufAlloc(ascir::Graph &graph);
}
#endif