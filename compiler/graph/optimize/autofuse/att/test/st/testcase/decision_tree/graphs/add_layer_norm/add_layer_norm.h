#ifndef ADD_LAYER_NORM_H_
#define ADD_LAYER_NORM_H_
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "graph/utils/graph_utils.h"

namespace ge {
using namespace ascir::cg;
using namespace att;
constexpr int64_t ID_NONE = -1;  // 取多少？
namespace dt {
void Add_Layer_Norm_Normal_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false);
void Add_Layer_Norm_Slice_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false);
void Add_Layer_Norm_Welford_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false);
}
}  // namespace ge

#endif
