#ifndef TEST_BRC_BUF_GRAPH_H_
#define TEST_BRC_BUF_GRAPH_H_
#include "ascir_ops.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace att {
//case1 : b轴为r轴
void BrcBufBeforeAutoFuse1(ge::AscGraph &graph);
void BrcBufAfterScheduler1(ge::AscGraph &graph);
void BrcBufAfterQueBufAlloc1(ge::AscGraph &graph);

//case2 : b轴非r轴
void BrcBufBeforeAutoFuse2(ge::AscGraph &graph);

//case3 : 无reduce节点
void BrcBufBeforeAutoFuse3(ge::AscGraph &graph);
void BrcBufAfterScheduler3(ge::AscGraph &graph);
void BrcBufAfterQueBufAlloc3(ge::AscGraph &graph);

//case4 : 无brc节点
void BrcBufBeforeAutoFuse4(ge::AscGraph &graph);
void BrcBufAfterScheduler4(ge::AscGraph &graph);
void BrcBufAfterQueBufAlloc4(ge::AscGraph &graph);
}
#endif