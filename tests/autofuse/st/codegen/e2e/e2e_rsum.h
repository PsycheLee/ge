#ifndef E2E_RSUM_H
#define E2E_RSUM_H

#include "ascendc_ir.h"

void LoadRsumStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumRAStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumRAStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumUbStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumInvalidAxisStore_BeforeAutofuse(ge::AscGraph &graph, ge::DataType data_type);
void LoadRsumInvalidAxisStore_AfterAutofuse(ge::AscGraph &graph, ge::DataType data_type);

#endif

