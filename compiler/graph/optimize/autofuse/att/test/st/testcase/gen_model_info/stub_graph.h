#ifndef STUB_GRAPH_H_
#define STUB_GRAPH_H_
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
using namespace ascir::ops;
namespace att {
void FaBeforeAutoFuse(ascir::Graph &graph);
void FaAfterSchedulerSplitBlockFirst(ascir::Graph &graph);
void FaAfterScheduler(ascir::Graph &graph);
void FaAfterQueBufAlloc(ascir::Graph &graph);
}
#endif
