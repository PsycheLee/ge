#ifndef STUB_MODEL_INFO_H_
#define STUB_MODEL_INFO_H_
#include "base/model_info.h"
namespace att {
ModelInfo CreateModelInfo(const ge::ExprType expr_type = ge::ExprType::kExprVariable);
ModelInfo GetMatmulL2TileInfo();
ModelInfo CreateCeilingModel();
}
#endif
