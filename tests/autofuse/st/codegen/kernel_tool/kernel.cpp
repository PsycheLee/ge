
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
#include "kernel_operator.h"
#include "autofuse_tiling_data.h"

using namespace AscendC;

KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);


/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCEND_API_UTILS_H__
#define __ASCEND_API_UTILS_H__

#include "kernel_operator.h"

namespace {

constexpr inline __aicore__ unsigned int Ceiling(float num) {
  int ceil_num = static_cast<int>(num);
  float epsilon = 1e-6;
  if (num >= epsilon) {
    return (num - static_cast<float>(ceil_num) < epsilon) ? ceil_num : (ceil_num + 1);
  } else {
    return (static_cast<float>(ceil_num) - num < epsilon) ? ceil_num : (ceil_num + 1);
  }
}

constexpr inline __aicore__ unsigned int Ceiling(unsigned int num) {
  return num;
}

constexpr inline __aicore__ unsigned int Ceiling(int num) {
  return num;
}

constexpr inline __aicore__ int64_t Floor(float num) {
  float epsilon = 1e-6;
  if (num >= epsilon) {
    return static_cast<int64_t>(num);
  } else {
    int64_t int_num = static_cast<int64_t>(num);
    return (static_cast<float>(int_num) - num  < epsilon) ? int_num : int_num - 1;
  }
}

constexpr inline __aicore__ int64_t Floor(int64_t num) {
  return num;
}

constexpr inline __aicore__ int Floor(int num) {
  return num;
}

constexpr inline __aicore__ unsigned int Floor(unsigned int num) {
  return num;
}

constexpr inline __aicore__ float Rational(float a, float b) {
  return (a / b);
}

template <typename T>
constexpr inline __aicore__ T Mod(T a, T b) {
  if constexpr (std::is_same<T, float>::value) {
    ASCENDC_ASSERT(((b > 1e-6) || (b < -1e-6)), {
      KERNEL_LOG(KERNEL_ERROR, "b can't be equal to 0, b is %f!", b);
    });
    int64_t trunc_num = static_cast<int>(a / b);
    return a - trunc_num * b;
  } else {
    ASCENDC_ASSERT(b != 0, {
      KERNEL_LOG(KERNEL_ERROR, "b can't be equal to 0, b is %d!", b);
    });
    return a % b;
  }
}
}
namespace KernelUtils {
static constexpr uint64_t CONST1 = 1;
static constexpr uint64_t CONST2 = 2;
static constexpr uint64_t CONST4 = 4;
static constexpr uint64_t CONST63 = 63;

constexpr inline __aicore__ int Ceil(float num) {
int ceil_num = (int)num;
return num == (float)ceil_num ? ceil_num : (ceil_num + 1);
}

template <typename T>
constexpr inline __aicore__ T Min(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Min(const T a, const Ts... ts) {
  return a > Min(ts...) ? Min(ts...) : a;
}


template <typename T>
constexpr inline __aicore__ T Max(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Max(const T a, const Ts... ts) {
  return a > Max(ts...) ? a : Max(ts...);
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Sum(const T a, const Ts... ts) {
  return (a + ... + ts);
}

template<typename DataType>
constexpr inline __aicore__ uint16_t BlkSize() {
  return ONE_BLK_SIZE / sizeof(DataType);
}

template<typename DataType>
constexpr inline __aicore__ uint32_t BlkNum(uint32_t size) {
  return size / BlkSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint16_t RptSize() {
  return ONE_REPEAT_BYTE_SIZE / sizeof(DataType);
}

template<typename DataType>
constexpr inline __aicore__ uint32_t RptNum(uint32_t size) {
  return size / RptSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint32_t MaxRptSize() {
  return MAX_REPEAT_NUM * RptSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint32_t BlkAlign(uint32_t size) {
  return (size * sizeof(DataType) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE / sizeof(DataType);
}

template<typename DataType>
constexpr inline __aicore__ uint32_t BlkFloorAlign(uint32_t size) {
  if ((size * sizeof(DataType) + 1) > ONE_BLK_SIZE) {
   return ((size * sizeof(DataType) + 1) - ONE_BLK_SIZE) / ONE_BLK_SIZE * ONE_BLK_SIZE / sizeof(DataType);
  }
  return 0U;
}

constexpr inline __aicore__ uint32_t SizeAlign(uint32_t size, uint32_t align_size) {
  return (size + align_size - 1) / align_size * align_size;
}

template <typename T, typename T1>
inline __aicore__ LocalTensor<T> NewTensor(LocalTensor<T1> &tmp_buf, uint32_t offset, uint32_t cnt) {
  AscendC::LocalTensor<T> alloc_buf = tmp_buf[offset].template ReinterpretCast<T>();
  alloc_buf.SetSize(cnt);
  return alloc_buf;
}

__aicore__ inline uint64_t FindNearestPower2(const uint64_t value) {
  if (value == 0) {
    return 0;
  } else if (value <= CONST2) {
    return CONST1;
  } else if (value <= CONST4) {
    return CONST2;
  } else {
    const uint64_t num = value - CONST1;
    const uint64_t pow = CONST63 - clz(num);
    return (CONST1 << pow);
  }
}

__aicore__ inline uint64_t CalLog2(uint64_t value) {
  uint64_t res = 0;
  while (value > CONST1) {
    value = value >> CONST1;
    res++;
  }
  return res;
}

}  // namespace KernelUtils

template <typename T>
constexpr inline __aicore__ T Min(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Min(const T a, const Ts... ts) {
  return KernelUtils::Min(a, ts...);
}


template <typename T>
constexpr inline __aicore__ T Max(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Max(const T a, const Ts... ts) {
  return KernelUtils::Max(a, ts...);
}

inline __aicore__ uint64_t Log(uint64_t value) {
  return KernelUtils::CalLog2(value);
}

inline __aicore__ float Pow(const int base, int exponent) {
  float result = 1.0;
  if (exponent >= 0) {
    for (int i = 0; i < exponent; ++i) {
      result *= base;
    }
  } else {
    exponent = -exponent;
    for (int i = 0; i < exponent; ++i) {
      result *= base;
    }
    result = 1 / result;
  }

  return result;
}

#endif // __ASCEND_API_UTILS_H__


#include "kernel_operator.h"

template <typename T>
inline __aicore__ void DataCopyPadExtend(const AscendC::LocalTensor<T> &dst,
                                         const AscendC::GlobalTensor<T> &src,
                                         uint32_t block_count, uint32_t block_len, uint32_t src_stride,
                                         uint32_t dst_stride) {
  uint32_t align_num = ONE_BLK_SIZE / sizeof(T);
  AscendC::DataCopyExtParams param;
  param.blockCount = block_count;
  param.blockLen = block_len * sizeof(T);
  param.srcStride = src_stride * sizeof(T);
  param.dstStride = dst_stride / align_num;

  AscendC::DataCopyPadExtParams<T> pad_params = {true, 0, 0, 0};
  AscendC::DataCopyPad(dst, src, param, pad_params);
}

template <typename T>
inline __aicore__ void DataCopyPadExtend(const AscendC::GlobalTensor<T> &dst,
                                      const AscendC::LocalTensor<T> &src,
                                      uint32_t block_count, uint32_t block_len, uint32_t src_stride,
                                      uint32_t dst_stride) {
  uint32_t align_num = ONE_BLK_SIZE / sizeof(T);
  AscendC::DataCopyExtParams param;
  param.blockCount = block_count;
  param.blockLen = block_len * sizeof(T);
  param.srcStride = src_stride / align_num;
  param.dstStride = dst_stride * sizeof(T);

  AscendC::DataCopyPad(dst, src, param);
}

template <typename T>
inline __aicore__ void DataCopyExtend(const AscendC::LocalTensor<T> &dst,
                                      const AscendC::LocalTensor<T> &src,
                                      const uint32_t size) {
  AscendC::DataCopy(dst, src, size);
}
inline __aicore__ void load_erf_store_general_0_nil_0_nil(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, ScheduleResult0G0TilingData t) {
const int z0_axis_size = t.s0;
const int z0_loop_size = z0_axis_size;
const int z0_actual_size = z0_axis_size;
const int z1_axis_size = t.s1;
const int z1_loop_size = z1_axis_size;
const int z1_actual_size = z1_axis_size;
const int z2_axis_size = t.s2;
const int z2_loop_size = z2_axis_size;
const int z2_actual_size = z2_axis_size;
const int z1t_axis_size = t.z1t_size;
const int z1t_tail_size = z1_loop_size % z1t_axis_size;
const int z1T_axis_size = z1_loop_size / z1t_axis_size;
const int z1T_loop_size = z1T_axis_size + (z1t_tail_size > 0);
const int z0z1T_axis_size = z0_loop_size * z1T_loop_size * 1;
const int z0z1T_loop_size = z0z1T_axis_size;
const int z0z1T_actual_size = z0z1T_axis_size;
const int z0z1Tb_axis_size = t.z0z1Tb_size;
const int z0z1Tb_tail_size = z0z1T_loop_size % z0z1Tb_axis_size;
const int z0z1TB_axis_size = z0z1T_loop_size / z0z1Tb_axis_size;
const int z0z1TB_loop_size = z0z1TB_axis_size + (z0z1Tb_tail_size > 0);
int block_dim = GetBlockIdx();
const int z0z1TB = block_dim % z0z1TB_loop_size; 

GlobalTensor<half> global_0;
global_0.SetGlobalBuffer((__gm__ half*)x);
GlobalTensor<half> global_3;
global_3.SetGlobalBuffer((__gm__ half*)y);

TPipe tpipe;

TBuf<TPosition::VECCALC> tmp_tbuf;
tpipe.InitBuffer(tmp_tbuf, 8192);
LocalTensor<uint8_t> tmp_buf = tmp_tbuf.Get<uint8_t>();


const uint32_t local_1_size = KernelUtils::BlkAlign<half>((t.z1t_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (t.s2 - 1) + 1);
const uint32_t local_1_que_buf_num = 2;
const uint32_t local_2_size = KernelUtils::BlkAlign<half>((t.z1t_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (t.s2 - 1) + 1);
const uint32_t local_2_que_buf_num = 2;


const uint32_t q0_size = KernelUtils::Max(local_1_size * sizeof(half));
const uint32_t q0_buf_num = KernelUtils::Max(local_1_que_buf_num);
TQue<TPosition::VECIN, 1> q0;
tpipe.InitBuffer(q0, q0_buf_num, KernelUtils::BlkAlign<uint8_t>(q0_size));

const uint32_t q1_size = KernelUtils::Max(local_2_size * sizeof(half));
const uint32_t q1_buf_num = KernelUtils::Max(local_2_que_buf_num);
TQue<TPosition::VECOUT, 1> q1;
tpipe.InitBuffer(q1, q1_buf_num, KernelUtils::BlkAlign<uint8_t>(q1_size));


int z0z1Tb_actual_size = z0z1TB < z0z1TB_axis_size ? z0z1Tb_axis_size : z0z1Tb_tail_size;
int z0z1Tb_loop_size = z0z1Tb_actual_size;
for (int z0z1Tb = 0; z0z1Tb < z0z1Tb_loop_size; z0z1Tb++) {
int z0z1T = z0z1TB * t.z0z1Tb_size + z0z1Tb;
int z0 = z0z1T / (z1T_loop_size * 1) % z0_loop_size;
int z1T = z0z1T / (1) % z1T_loop_size;
int z1t_actual_size = z1T < z1T_axis_size ? z1t_axis_size : z1t_tail_size;
int z1t_loop_size = z1t_actual_size;
uint32_t q0_reuse0_offset = 0;
LocalTensor<uint8_t> q0_buf = q0.AllocTensor<uint8_t>();
const uint32_t local_1_actual_size = (z1t_actual_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (z2_actual_size - 1) + 1;
LocalTensor<half> local_1;
local_1 = q0_buf[q0_reuse0_offset].template ReinterpretCast<half>();
DataCopyPadExtend(local_1, global_0[z0 * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size) + 0], z1t_actual_size, t.s2, 0, ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) - t.s2);
q0.EnQue(q0_buf);

q0_buf = q0.DeQue<uint8_t>();
uint32_t q1_reuse1_offset = 0;
LocalTensor<uint8_t> q1_buf = q1.AllocTensor<uint8_t>();
const uint32_t local_2_actual_size = (z1t_actual_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (z2_actual_size - 1) + 1;
LocalTensor<half> local_2;
local_2 = q1_buf[q1_reuse1_offset].template ReinterpretCast<half>();
Erf(local_2[0], local_1[0], tmp_buf,local_1_actual_size);
q1.EnQue(q1_buf);
q0.FreeTensor(q0_buf);

q1_buf = q1.DeQue<uint8_t>();
DataCopyPadExtend(global_3[z0 * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size) + 0], local_2, z1t_actual_size, t.s2, ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) - t.s2, 0);
q1.FreeTensor(q1_buf);

}
}
inline __aicore__ void load_erf_store_general_0_nil_0_nil(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, ScheduleResult1G0TilingData t) {
const int z0_axis_size = t.s0;
const int z0_loop_size = z0_axis_size;
const int z0_actual_size = z0_axis_size;
const int z1_axis_size = t.s1;
const int z1_loop_size = z1_axis_size;
const int z1_actual_size = z1_axis_size;
const int z2_axis_size = t.s2;
const int z2_loop_size = z2_axis_size;
const int z2_actual_size = z2_axis_size;
const int z1t_axis_size = t.z1t_size;
const int z1t_tail_size = z1_loop_size % z1t_axis_size;
const int z1T_axis_size = z1_loop_size / z1t_axis_size;
const int z1T_loop_size = z1T_axis_size + (z1t_tail_size > 0);
const int z0z1T_axis_size = z0_loop_size * z1T_loop_size * 1;
const int z0z1T_loop_size = z0z1T_axis_size;
const int z0z1T_actual_size = z0z1T_axis_size;
const int z0z1Tb_axis_size = t.z0z1Tb_size;
const int z0z1Tb_tail_size = z0z1T_loop_size % z0z1Tb_axis_size;
const int z0z1TB_axis_size = z0z1T_loop_size / z0z1Tb_axis_size;
const int z0z1TB_loop_size = z0z1TB_axis_size + (z0z1Tb_tail_size > 0);
int block_dim = GetBlockIdx();
const int z0z1TB = block_dim % z0z1TB_loop_size; 

GlobalTensor<half> global_0;
global_0.SetGlobalBuffer((__gm__ half*)x);
GlobalTensor<half> global_3;
global_3.SetGlobalBuffer((__gm__ half*)y);

TPipe tpipe;

TBuf<TPosition::VECCALC> tmp_tbuf;
tpipe.InitBuffer(tmp_tbuf, 8192);
LocalTensor<uint8_t> tmp_buf = tmp_tbuf.Get<uint8_t>();


const uint32_t local_1_size = KernelUtils::BlkAlign<half>((t.z1t_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (t.s2 - 1) + 1);
const uint32_t local_1_que_buf_num = 2;
const uint32_t local_2_size = KernelUtils::BlkAlign<half>((t.z1t_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (t.s2 - 1) + 1);
const uint32_t local_2_que_buf_num = 2;


const uint32_t q0_size = KernelUtils::Max(local_1_size * sizeof(half));
const uint32_t q0_buf_num = KernelUtils::Max(local_1_que_buf_num);
TQue<TPosition::VECIN, 1> q0;
tpipe.InitBuffer(q0, q0_buf_num, KernelUtils::BlkAlign<uint8_t>(q0_size));

const uint32_t q1_size = KernelUtils::Max(local_2_size * sizeof(half));
const uint32_t q1_buf_num = KernelUtils::Max(local_2_que_buf_num);
TQue<TPosition::VECOUT, 1> q1;
tpipe.InitBuffer(q1, q1_buf_num, KernelUtils::BlkAlign<uint8_t>(q1_size));


int z0z1Tb_actual_size = z0z1TB < z0z1TB_axis_size ? z0z1Tb_axis_size : z0z1Tb_tail_size;
int z0z1Tb_loop_size = z0z1Tb_actual_size;
for (int z0z1Tb = 0; z0z1Tb < z0z1Tb_loop_size; z0z1Tb++) {
int z0z1T = z0z1TB * t.z0z1Tb_size + z0z1Tb;
int z0 = z0z1T / (z1T_loop_size * 1) % z0_loop_size;
int z1T = z0z1T / (1) % z1T_loop_size;
int z1t_actual_size = z1T < z1T_axis_size ? z1t_axis_size : z1t_tail_size;
int z1t_loop_size = z1t_actual_size;
uint32_t q0_reuse0_offset = 0;
LocalTensor<uint8_t> q0_buf = q0.AllocTensor<uint8_t>();
const uint32_t local_1_actual_size = (z1t_actual_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (z2_actual_size - 1) + 1;
LocalTensor<half> local_1;
local_1 = q0_buf[q0_reuse0_offset].template ReinterpretCast<half>();
DataCopyPadExtend(local_1, global_0[z0 * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size) + 0], z1t_actual_size, t.s2, 0, ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) - t.s2);
q0.EnQue(q0_buf);

q0_buf = q0.DeQue<uint8_t>();
uint32_t q1_reuse1_offset = 0;
LocalTensor<uint8_t> q1_buf = q1.AllocTensor<uint8_t>();
const uint32_t local_2_actual_size = (z1t_actual_size - 1) * ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) + (z2_actual_size - 1) + 1;
LocalTensor<half> local_2;
local_2 = q1_buf[q1_reuse1_offset].template ReinterpretCast<half>();
Erf(local_2[0], local_1[0], tmp_buf,local_1_actual_size);
q1.EnQue(q1_buf);
q0.FreeTensor(q0_buf);

q1_buf = q1.DeQue<uint8_t>();
DataCopyPadExtend(global_3[z0 * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size) + 0], local_2, z1t_actual_size, t.s2, ((uint32_t)(int32_t)(16 * Ceiling((Rational(1 , 16) * t.s2)))) - t.s2, 0);
q1.FreeTensor(q1_buf);

}
}
extern "C" __global__ __aicore__ void load_erf_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR gm_tiling_data) {
  REGISTER_TILING_DEFAULT(AutofuseTilingData);
  GET_TILING_DATA(t, gm_tiling_data);
  if(t.tiling_key == 0) {
    if (t.schedule_result0_g0_tiling_data.tiling_key == 0) {
      load_erf_store_general_0_nil_0_nil(x, y, workspace, t.schedule_result0_g0_tiling_data);
    }
  } else if (t.tiling_key == 1) {
    if (t.schedule_result1_g0_tiling_data.tiling_key == 0) {
      load_erf_store_general_0_nil_0_nil(x, y, workspace, t.schedule_result1_g0_tiling_data);
    }
  }
}
