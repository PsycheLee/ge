#include <sstream>

#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"
#include "api_call_utils.h"

#include "load_api_call.h"

using namespace ge::ops;
using namespace ge::ascir_op;

namespace {
constexpr uint64_t kDmaMaxLen = 2U;
}
namespace codegen {
Status LoadApiCall::ParseAttr(const ascir::NodeView &node) {
  (void)node->attr.ir_attr->GetAttrValue("offset", offset_);
  return ge::SUCCESS;
}

Status LoadApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                             const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                             std::string &result) const {
  std::stringstream ss;
  const auto &gm = inputs[0].get();
  const auto &ub = outputs[0].get();
  DataCopyParams param;
  (void)CalculateDmaParams(ub, ub, param);
  std::string gm_offset = ub.is_ub_scalar ? "0" : tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides);
  if (param.repeats.size() <= kDmaMaxLen) {
    DmaParams dma_param;
    SetDmaParams(tpipe, param, dma_param, true);
    ss << "DataCopyPadExtend(" << ub << ", " << gm << "[" << gm_offset << " + " << tpipe.tiler.Size(offset_) << "], "
       << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ");" << std::endl;
  } else {
    CreateDmaCall(tpipe, gm, ub, gm_offset, param, offset_, ss, true);
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status LoadApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             std::string &result) const {
  std::vector<std::reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<std::reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }

  std::stringstream ss;
  // apicall pre process
  std::string pre_result;
  GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                    "Codegen generate API call pre_p failed");
  ss << pre_result;

  std::string local_result;
  GE_CHK_STATUS_RET(Generate(tpipe, current_axis, input_tensors, output_tensors, local_result),
                    "Codegen generate API call failed, api_name: %s", this->api_name_.c_str());
  ss << local_result;

  // apicall post precess
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(Load, LoadApiCall, Load);
static ApiCallRegister<LoadApiCall> register_load_api_call("LoadApiCall");
}  // namespace codegen