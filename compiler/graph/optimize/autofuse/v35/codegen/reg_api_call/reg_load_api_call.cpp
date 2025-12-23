#include "reg_load_api_call.h"

#include <sstream>

#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "reg_api_call_utils.h"
#include "api_call/utils/api_call_factory.h"

using namespace ge::ops;
using namespace ge::ascir_op;

namespace {
constexpr uint64_t kDmaMaxLen = 2U;
}
namespace codegen {
Status LoadRegApiCall::ParseAttr(const ascir::NodeView &node) {
  (void)node->attr.ir_attr->GetAttrValue("offset", offset_);
  return ge::SUCCESS;
}

Status LoadRegApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                std::string &result) const {
  std::stringstream ss;
  const auto &gm = inputs[0].get();
  const auto &ub = outputs[0].get();
  if (this->api_call_context.scene == ApiScene::kCVFuseGMLoadStore) {
    std::string dtype_name;
    Tensor::DtypeName(gm.dtype, dtype_name);
    ss << "DataCopyPadExtend<" << dtype_name << ", AscendC::PaddingMode::Normal>(" << ub << ", " << gm << "[offset], "
       << "curAivM, curAivN, (shapeN - curAivN), 0);" << std::endl;
  } else {
    DataCopyParams param;
    bool status = CalculateDmaParams(tpipe, ub, ub, param, true);
    GE_ASSERT_TRUE(status, "CalculateDmaParams failed");
    std::string gm_offset = ub.is_ub_scalar ? "0" : tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides);
    CreateEnhanceDmaCall(tpipe, gm, ub, gm_offset, param, offset_, ss, true);
  }

  result = ss.str();
  return ge::SUCCESS;
}
static ApiCallRegister<LoadRegApiCall> register_load_reg_api_call("LoadRegApiCall");
}  // namespace codegen