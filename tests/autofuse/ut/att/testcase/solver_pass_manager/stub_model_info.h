#ifndef STUB_MODEL_INFO_H_
#define STUB_MODEL_INFO_H_
#include "base/model_info.h"
#include "graph/symbolizer/symbolic.h"
namespace att {
ModelInfo CreateModelInfo(const uint32_t m_align = 1u,
                          const ge::ExprType expr_type = ge::ExprType::kExprVariable);
}
#endif
