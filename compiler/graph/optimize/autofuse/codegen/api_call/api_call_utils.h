#ifndef __AUTOFUSE_API_CALL_UTILS_H__
#define __AUTOFUSE_API_CALL_UTILS_H__

#include "../codegen_kernel.h"

namespace codegen {

// Load/Store参数数据结构，最内层for循环作为burstlen
struct DataCopyParams {
  std::vector<ascir::SizeExpr> repeats;
  std::vector<ascir::SizeExpr> gm_strides;
  std::vector<ascir::SizeExpr> ub_strides;
};

struct DmaParams {
  std::string block_count = "1";
  std::string block_len = "1";  // 这里的单位是数字个数，在DataCopyExtend中会转换成字节数
  std::string src_stride = "0";
  std::string dst_stride = "0";
  std::string gm_offset = "0";
  std::string ub_offset = "0";
};

struct AxisInfo {
  ascir::SizeExpr prev_repeat = ge::ops::One;
  ascir::SizeExpr prev_axis_stride = ge::ops::One;
  ascir::SizeExpr prev_vectorized_axis_stride = ge::ops::One;
};

bool CalculateDmaParams(const Tensor &gm_tensor, const Tensor &ub_tensor, DataCopyParams &param);
void SetDmaParams(const TPipe &tpipe, const DataCopyParams &data_copy_param, DmaParams &dma_param, bool copy_in,
                  bool need_swap = false);
void CreateDmaCall(const TPipe &tpipe, const Tensor &input, const Tensor &output, const string &gm_offset,
                   const DataCopyParams &param, const ascir::SizeExpr &offset, std::stringstream &ss, bool copy_in);
void CreateOuterFor(const TPipe &tpipe, const std::vector<ascir::SizeExpr> &outer_repeats, const std::stringstream &ss1,
                    std::stringstream &ss, size_t cur_idx);
void GetOneAxisSize(const TPipe &tpipe, const Tensor &tensor, const uint32_t idx, std::stringstream &ss);
}  // namespace codegen

#endif