#ifndef FA_H_
#define FA_H_
#include "gen_model_info.h"
#include "ascir_ops.h"

namespace att {
namespace dt {
void FaBeforeAutoFuse(ge::AscGraph &graph, std::vector<std::vector<int64_t>> &ranges);
void FaAfterSchedulerSplitBlockFirst(ge::AscGraph &graph);
void FaAfterScheduler(ge::AscGraph &graph);
void FaAfterQueBufAlloc(ge::AscGraph &graph);
}
}
#endif
