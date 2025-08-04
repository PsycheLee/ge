#include "reg_api_call_utils.h"

namespace {
constexpr size_t kDmaMaxLen = 2U;
constexpr size_t kFourAxisNum = 4U;
}  // namespace

namespace codegen {
// A5场景，拷贝指令增强，可以通过loop_mode_params消掉另外两层for循环
void SetLoopModeParams(const TPipe &tpipe, const DataCopyParams &data_copy_param, LoopModeParams &loop_mode_param,
                       bool copy_in) {
  int64_t total_len = data_copy_param.repeats.size();
  if (total_len <= kDmaMaxLen) {
    return;
  }

  int64_t loop_idx = 0;
  for (int64_t idx = total_len - 1 - kDmaMaxLen; idx >= 0; idx--) {
    if (loop_idx > 1) {
      break;
    }
    loop_mode_param.loop_size[loop_idx] = tpipe.tiler.ActualSize(data_copy_param.repeats[idx]);
    loop_mode_param.loop_src_stride[loop_idx] =
        copy_in ? tpipe.tiler.Size(data_copy_param.gm_strides[idx]) : tpipe.tiler.Size(data_copy_param.ub_strides[idx]);
    loop_mode_param.loop_dst_stride[loop_idx] =
        copy_in ? tpipe.tiler.Size(data_copy_param.ub_strides[idx]) : tpipe.tiler.Size(data_copy_param.gm_strides[idx]);
    loop_idx++;
  }
}

std::string GenLoopModeParams(const LoopModeParams &loop_mode_param, int64_t input_dtype_size,
                              int64_t output_dtype_size) {
  std::stringstream ss;
  ss << "{" << loop_mode_param.loop_size[0] << ", " << loop_mode_param.loop_size[1] << ", "
     << loop_mode_param.loop_src_stride[0] << " * " << input_dtype_size << ", " << loop_mode_param.loop_dst_stride[0]
     << " * " << output_dtype_size << ", " << loop_mode_param.loop_src_stride[1] << " * " << input_dtype_size << ", "
     << loop_mode_param.loop_dst_stride[1] << " * " << output_dtype_size << "}";
  return ss.str();
}

void CreateBaseDmaCall(const TPipe &tpipe, const Tensor &input, const Tensor &output, const DmaParams &dma_param,
                       std::stringstream &ss, bool copy_in) {
  if (copy_in) {
    ss << "DataCopyPadExtend(" << output << ", " << input << "[" << dma_param.gm_offset << "], "
       << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ");" << std::endl;
    return;
  }
  ss << "DataCopyPadExtend(" << output << "[" << dma_param.gm_offset << "], " << input << ", " << dma_param.block_count
     << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", " << dma_param.dst_stride << ");"
     << std::endl;
}

void CreateBaseEnhanceDmaCall(const TPipe &tpipe, const Tensor &input, const Tensor &output, const DmaParams &dma_param,
                              const LoopModeParams &loop_mode_param, std::stringstream &ss, bool copy_in) {
  if (copy_in) {
    ss << "DataCopyPadExtend(" << output << "[" << dma_param.ub_offset << "], " << input << "[" << dma_param.gm_offset
       << "], " << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
       << dma_param.dst_stride << ", "
       << GenLoopModeParams(loop_mode_param, ge::GetSizeByDataType(input.dtype), ge::GetSizeByDataType(output.dtype))
       << ");" << std::endl;
    return;
  }
  ss << "DataCopyPadExtend(" << output << "[" << dma_param.gm_offset << "], " << input << "[" << dma_param.ub_offset
     << "], " << dma_param.block_count << ", " << dma_param.block_len << ", " << dma_param.src_stride << ", "
     << dma_param.dst_stride << ", "
     << GenLoopModeParams(loop_mode_param, ge::GetSizeByDataType(input.dtype), ge::GetSizeByDataType(output.dtype))
     << ");" << std::endl;
}

void CreateEnhanceDmaCall(const TPipe &tpipe, const Tensor &input, const Tensor &output, const string &gm_offset,
                          const DataCopyParams &data_copy_param, const ascir::SizeExpr &offset, std::stringstream &ss,
                          bool copy_in) {
  int64_t total_len = data_copy_param.repeats.size();
  DmaParams dma_param;
  SetDmaParams(tpipe, data_copy_param, dma_param, copy_in);
  dma_param.gm_offset = gm_offset + " + " + tpipe.tiler.Size(offset);
  LoopModeParams loop_mode_param;
  SetLoopModeParams(tpipe, data_copy_param, loop_mode_param, copy_in);
  if (total_len <= kDmaMaxLen) {
    CreateBaseDmaCall(tpipe, input, output, dma_param, ss, copy_in);
    return;
  }

  if (total_len > kDmaMaxLen && total_len <= kFourAxisNum) {
    CreateBaseEnhanceDmaCall(tpipe, input, output, dma_param, loop_mode_param, ss, copy_in);
    return;
  }

  // 超过四层for循环，需要外抛
  std::vector<ascir::SizeExpr> gm_stride(data_copy_param.gm_strides.begin(),
                                         data_copy_param.gm_strides.end() - kFourAxisNum);
  std::vector<ascir::SizeExpr> ub_stride(data_copy_param.ub_strides.begin(),
                                         data_copy_param.ub_strides.end() - kFourAxisNum);
  std::vector<ascir::SizeExpr> repeats(data_copy_param.repeats.begin(), data_copy_param.repeats.end() - kFourAxisNum);
  std::string gm_inner_offset = CalcInnerOffset(tpipe, gm_stride);
  std::string ub_inner_offset = CalcInnerOffset(tpipe, ub_stride);
  std::stringstream ss1;
  dma_param.gm_offset = gm_offset + " + " + tpipe.tiler.Size(offset) + " + " + gm_inner_offset;
  dma_param.ub_offset = ub_inner_offset;
  CreateBaseEnhanceDmaCall(tpipe, input, output, dma_param, loop_mode_param, ss1, copy_in);
  CreateOuterFor(tpipe, repeats, ss1, ss, 0);
}
}  // namespace codegen