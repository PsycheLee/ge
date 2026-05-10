/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_API_REGBASE_TRANSPOSE_H
#define ASCENDC_API_REGBASE_TRANSPOSE_H

using namespace AscendC;
template <typename T, uint8_t dim>
__aicore__ inline GenOneDimTransposeIndex(__ubuf__ T *dst_idx, const int64_t (&dst_dims)[dim],
                                          const int64_t (&src_strides)[dim], const int64_t (&dst_strides)[dim]) {
  uint16_t vl_size = static_cast<uint16_t>(GetVecLen() / sizeof(T));
  auto cal_cnt = dst_dims[0];
  uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(cal_cnt, vl_size));
  auto last_dim_src_offset = src_strides[0];
  MicroAPI::RegTensor<T> idx_reg;
  MicroAPI::RegTensor<T> dst_reg;
  // idx_reg init: 0~(VL-1)
  MicroAPI::Arange(idx_reg, 0);
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeat_time; i++) {
    mask = UpdateMask<RangeType_>(cal_cnt);
    MicroAPI::Muls(dst_reg, idx_reg, last_dim_src_offset, mask);
    MicroAPI::DataCopy(dst_idx + i * vl_size, dst_reg, mask);
    MicroAPI::Adds(idx_reg, idx_reg, vl_size, mask);
  }
}

template <typename T, uint8_t dim>
__aicore__ inline GenTwoDimTransposeIndex(__ubuf__ T *dst_idx, const int64_t (&dst_dims)[dim],
                                          const int64_t (&src_strides)[dim], const int64_t (&dst_strides)[dim]) {
  uint16_t vl_size = static_cast<uint16_t>(GetVecLen() / sizeof(T));
  auto cal_cnt = dst_dims[0] * dst_dims[1];
  uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(cal_cnt, vl_size));
  auto last_dim_src_offset = src_strides[0];
  auto second_last_dim_src_offset = src_strides[1];
  auto last_dim_size = dst_dims[0];

  MicroAPI::RegTensor<T> idx_reg;
  MicroAPI::RegTensor<T> dst_reg;
  MicroAPI::RegTensor<T> dim0_reg;
  MicroAPI::RegTensor<T> dim1_reg;
  // idx_reg init: 0~(VL-1)
  MicroAPI::Arange(idx_reg, 0);
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeat_time; i++) {
    mask = UpdateMask<RangeType_>(cal_cnt);
    MicroAPI::Divs(dim0_reg, idx_reg, last_dim_size, mask);
    MicroAPI::Copy(dim1_reg, dim0_reg);
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_size, mask);
    MicroAPI::Sub(dim0_reg, idx_reg, dim0_reg, mask);
    // index: index_dim0 * dim0_in_offset + index_dim1 * dim1_in_offset
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_src_offset, mask);
    MicroAPI::Muls(dim1_reg, dim1_reg, second_last_dim_src_offset, mask);
    MicroAPI::Add(dst_reg, dim0_reg, dim1_reg, mask);
    MicroAPI::DataCopy(dst_idx + i * vl_size, dst_reg, mask);
    MicroAPI::Adds(idx_reg, idx_reg, vl_size, mask);
  }
}

template <typename T, uint8_t dim>
__aicore__ inline GenThreeDimTransposeIndex(__ubuf__ T *dst_idx, const int64_t (&dst_dims)[dim],
                                            const int64_t (&src_strides)[dim], const int64_t (&dst_strides)[dim]) {
  uint16_t vl_size = static_cast<uint16_t>(GetVecLen() / sizeof(T));
  auto cal_cnt = dst_dims[0] * dst_dims[1] * dst_dims[2];
  uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(cal_cnt, vl_size));
  auto last_dim_src_offset = src_strides[0];
  auto second_last_dim_src_offset = src_strides[1];
  auto third_last_dim_src_offset = src_strides[2];
  auto last_dim_size = dst_dims[0];
  auto second_last_dim_size = dst_dims[1];
  auto last_two_dim_size = dst_dims[1] * dst_dims[0];

  MicroAPI::RegTensor<T> idx_reg;
  MicroAPI::RegTensor<T> dst_reg;
  MicroAPI::RegTensor<T> dim0_reg;
  MicroAPI::RegTensor<T> dim1_reg;
  MicroAPI::RegTensor<T> dim2_reg;
  MicroAPI::RegTensor<T> tmp_reg;
  // idx_reg init: 0~(VL-1)
  MicroAPI::Arange(idx_reg, 0);
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeat_time; i++) {
    mask = UpdateMask<RangeType_>(cal_cnt);
    MicroAPI::Divs(dim0_reg, idx_reg, last_dim_size, mask);
    MicroAPI::Copy(dim1_reg, dim0_reg);
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_size, mask);
    MicroAPI::Sub(dim0_reg, idx_reg, dim0_reg, mask);

    MicroAPI::Divs(tmp_reg, dim1_reg, second_last_dim_size, mask);
    MicroAPI::Muls(tmp_reg, tmp_reg, second_last_dim_size, mask);
    MicroAPI::Sub(dim1_reg, dim1_reg, tmp_reg, mask);

    MicroAPI::Divs(dim2_reg, idx_reg, last_two_dim_size, mask);
    // index: index_dim0 * dim0_in_offset + index_dim1 * dim1_in_offset + index_dim2 * dim2_in_offset
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_src_offset, mask);
    MicroAPI::Muls(dim1_reg, dim1_reg, second_last_dim_src_offset, mask);
    MicroAPI::Muls(dim2_reg, dim2_reg, third_last_dim_src_offset, mask);
    MicroAPI::Add(dst_reg, dim0_reg, dim1_reg, mask);
    MicroAPI::Add(dst_reg, dst_reg, dim2_reg, mask);
    MicroAPI::DataCopy(dst_idx + i * vl_size, dst_reg, mask);
    MicroAPI::Adds(idx_reg, idx_reg, vl_size, mask);
  }
}

template <typename T, uint8_t dim>
__aicore__ inline GenFourDimTransposeIndex(__ubuf__ T *dst_idx, const int64_t (&dst_dims)[dim],
                                           const int64_t (&src_strides)[dim], const int64_t (&dst_strides)[dim]) {
  uint16_t vl_size = static_cast<uint16_t>(GetVecLen() / sizeof(T));
  auto cal_cnt = dst_dims[0] * dst_dims[1] * dst_dims[2] * dst_dims[3];
  uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(cal_cnt, vl_size));
  auto last_dim_src_offset = src_strides[0];
  auto second_last_dim_src_offset = src_strides[1];
  auto third_last_dim_src_offset = src_strides[2];
  auto fourth_last_dim_src_offset = src_strides[3];
  auto last_dim_size = dst_dims[0];
  auto second_last_dim_size = dst_dims[1];
  auto third_last_dim_size = dst_dims[2];
  auto last_three_dim_size = dst_dims[2] * dst_dims[1] * dst_dims[0];

  MicroAPI::RegTensor<T> idx_reg;
  MicroAPI::RegTensor<T> dst_reg;
  MicroAPI::RegTensor<T> dim0_reg;
  MicroAPI::RegTensor<T> dim1_reg;
  MicroAPI::RegTensor<T> dim2_reg;
  MicroAPI::RegTensor<T> dim3_reg;
  MicroAPI::RegTensor<T> tmp_reg;
  // idx_reg init: 0~(VL-1)
  MicroAPI::Arange(idx_reg, 0);
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeat_time; i++) {
    mask = UpdateMask<RangeType_>(cal_cnt);
    MicroAPI::Divs(dim0_reg, idx_reg, last_dim_size, mask);
    MicroAPI::Copy(dim1_reg, dim0_reg);
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_size, mask);
    MicroAPI::Sub(dim0_reg, idx_reg, dim0_reg, mask);

    MicroAPI::Divs(tmp_reg, dim1_reg, second_last_dim_size, mask);
    MicroAPI::Copy(dim2_reg, tmp_reg);
    MicroAPI::Muls(tmp_reg, tmp_reg, second_last_dim_size, mask);
    MicroAPI::Sub(dim1_reg, dim1_reg, tmp_reg, mask);

    MicroAPI::Divs(tmp_reg, dim2_reg, third_last_dim_size, mask);
    MicroAPI::Muls(tmp_reg, tmp_reg, third_last_dim_size, mask);
    MicroAPI::Sub(dim2_reg, dim2_reg, tmp_reg, mask);

    MicroAPI::Divs(dim3_reg, idx_reg, last_three_dim_size, mask);
    // index: index_dim0 * dim0_in_offset + index_dim1 * dim1_in_offset + index_dim2 * dim2_in_offset
    MicroAPI::Muls(dim0_reg, dim0_reg, last_dim_src_offset, mask);
    MicroAPI::Muls(dim1_reg, dim1_reg, second_last_dim_src_offset, mask);
    MicroAPI::Muls(dim2_reg, dim2_reg, third_last_dim_src_offset, mask);
    MicroAPI::Muls(dim3_reg, dim3_reg, fourth_last_dim_src_offset, mask);
    MicroAPI::Add(dst_reg, dim0_reg, dim1_reg, mask);
    MicroAPI::Add(tmp_reg, dim2_reg, dim3_reg, mask);
    MicroAPI::Add(dst_reg, dst_reg, tmp_reg, mask);
    MicroAPI::DataCopy(dst_idx + i * vl_size, dst_reg, mask);
    MicroAPI::Adds(idx_reg, idx_reg, vl_size, mask);
  }
}

sing namespace AscendC;
template <typename T, uint8_t dim>
__aicore__ inline GenTransposeIndex(const LocalTenosr<T> dst_idx, const int64_t (&dst_dims)[dim],
                                    const int64_t (&src_strides)[dim], const int64_t (&dst_strides)[dim]) {
  __ubuf__ T *srcUb = (__ubuf__ T *)dst_idx.GetPhyAddr();
  if (dim == 1) {
    GenOneDimTransposeIndex<T, dim>(dst_idx, dst_dims, src_strides, dst_strides);
  } else if (dim == 2) {
    GenTwoDimTransposeIndex<T, dim>(dst_idx, dst_dims, src_strides, dst_strides);
  } else if (dim == 3) {
    GenThreeDimTransposeIndex<T, dim>(dst_idx, dst_dims, src_strides, dst_strides);
  } else if (dim == 4) {
    GenFourDimTransposeIndex<T, dim>(dst_idx, dst_dims, src_strides, dst_strides);
  }
}
