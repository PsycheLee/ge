#include <sstream>

#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"
#include "api_call_utils.h"

#include "store_api_call.h"

using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;
namespace {
constexpr uint64_t kDmaMaxLen = 2U;
}

namespace codegen {
Status StoreApiCall::ParseAttr(const ascir::NodeView &node) {
  // 存在多个Store写同一个Tensor不同offset的场景, repeats用当前Store节点的
  repeats_ = node->outputs[0U].attr.repeats;
  (void)node->attr.ir_attr->GetAttrValue("offset", offset_);
  return ge::SUCCESS;
}

Status StoreApiCall::PreProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                std::string &result) const {
  GE_ASSERT_TRUE(!outputs.empty());
  const_cast<Tensor &>(outputs.front().get()).axis_size = repeats_;
  GE_ASSERT_SUCCESS(ApiCall::PreProcess(tpipe, current_axis, outputs, result));
  return ge::SUCCESS;
}

Status StoreApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                              const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                              const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                              std::string &result) const {
  std::stringstream ss;
  const auto &gm = outputs[0].get();
  const auto &ub = inputs[0].get();
  DataCopyParams param;

  bool status = CalculateDmaParams(gm, gm, param);
  GE_ASSERT_TRUE(status, "CalculateDmaParams failed");
  std::string gm_offset = tpipe.tiler.Offset(current_axis, gm.axis, gm.axis_strides);
  if (param.repeats.size() <= kDmaMaxLen) {
    DmaParams dma_param;
    SetDmaParams(tpipe, param, dma_param, false);
    ss << "DataCopyPadExtend(" << gm << "[" << gm_offset << " + " << tpipe.tiler.Size(offset_) << "], " << ub << ", "
       << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ");" << std::endl;
  } else {
    CreateDmaCall(tpipe, ub, gm, gm_offset, param, offset_, ss, false);
  }

  if (ub.is_load_link_store_and_vec) {
    std::string offset = offset_.Str().get();
    offset = GenValidName(offset);
    std::hash<std::string> hasher;
    size_t hasher_value = hasher(offset);
    std::stringstream ss_event_id;
    std::stringstream ss_sync_flag_id;
    ss_event_id << ub << "_e_mte3_2_mte2_" << offset;
    ss_sync_flag_id << ub << "_s_mte3_2_mte2_" << offset;
    ss << "auto " << ss_event_id.str() << " = tpipe.AllocEventID<HardEvent::MTE3_MTE2>();" << std::endl;
    ss << "TQueSync<PIPE_MTE3, PIPE_MTE2> " << ss_sync_flag_id.str() << ";" << std::endl;
    ss << ss_sync_flag_id.str() << ".SetFlag(" << ss_event_id.str() << ");" << std::endl;
    ss << ss_sync_flag_id.str() << ".WaitFlag(" << ss_event_id.str() << ");" << std::endl;
    ss << "tpipe.ReleaseEventID<HardEvent::MTE3_MTE2>(" << ss_event_id.str() << ");" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status StoreApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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

REGISTER_API_CALL_INFO(Store, StoreApiCall, Store);
static ApiCallRegister<StoreApiCall> register_store_api_call("StoreApiCall");
}  // namespace codegen