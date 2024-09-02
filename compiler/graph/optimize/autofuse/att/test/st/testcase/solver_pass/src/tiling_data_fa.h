#ifndef ATT_TILING_DATA_H_
#define ATT_TILING_DATA_H_
#include <stdint.h>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
  // definitions of BaseParams
    TILING_DATA_FIELD_DEF(uint32_t, bngs1Tb_size)
    TILING_DATA_FIELD_DEF(uint32_t, s1t_size)
    TILING_DATA_FIELD_DEF(uint32_t, s1tt2_size)
    TILING_DATA_FIELD_DEF(uint32_t, s1tt_size)
    TILING_DATA_FIELD_DEF(uint32_t, s2t_size)

  // definitions of HardWareParams
    TILING_DATA_FIELD_DEF(uint32_t, CORENUM)
    TILING_DATA_FIELD_DEF(uint32_t, GM)
    TILING_DATA_FIELD_DEF(uint32_t, UB)

  // definitions of InputParams
    TILING_DATA_FIELD_DEF(uint32_t, B)
    TILING_DATA_FIELD_DEF(uint32_t, BL)
    TILING_DATA_FIELD_DEF(uint32_t, D)
    TILING_DATA_FIELD_DEF(uint32_t, G)
    TILING_DATA_FIELD_DEF(uint32_t, N)
    TILING_DATA_FIELD_DEF(uint32_t, S1)
    TILING_DATA_FIELD_DEF(uint32_t, S2)


  // definitions of ApiParams
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm1_tiling)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm2_tiling)
    TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, flashSoftmax_tiling)

  // definitions of AttrParams
    TILING_DATA_FIELD_DEF(int32_t, head_num)

  // definitions of BufParams
    TILING_DATA_FIELD_DEF(uint32_t, BUF0)
    TILING_DATA_FIELD_DEF(uint32_t, BUF1)
    TILING_DATA_FIELD_DEF(uint32_t, BUF2)
    TILING_DATA_FIELD_DEF(uint32_t, BUF3)
    TILING_DATA_FIELD_DEF(uint32_t, BUF4)
    TILING_DATA_FIELD_DEF(uint32_t, BUF5)
    TILING_DATA_FIELD_DEF(uint32_t, Q0)
    TILING_DATA_FIELD_DEF(uint32_t, Q1)
    TILING_DATA_FIELD_DEF(uint32_t, Q2)
    TILING_DATA_FIELD_DEF(uint32_t, Q3)
    TILING_DATA_FIELD_DEF(uint32_t, Q4)
    TILING_DATA_FIELD_DEF(uint32_t, Q5)
    TILING_DATA_FIELD_DEF(uint32_t, Q6)

  // definitions of CoreParams
// 参数：{轴}_tail_size
// 含义：本轴的最后一次循环，需要循环多少次最内轴元素
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)
// 计算公式：{轴}_tail_size = {轴的父轴}_size % {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, bngs1Tb_tail_size)
// 参数：{轴}_loop_num
// 含义：本轴的父轴需要循环多少次本轴
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)
// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)
//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, bngs1Tb_loop_num)
// 参数：{轴}_tail_size
// 含义：本轴的最后一次循环，需要循环多少次最内轴元素
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)
// 计算公式：{轴}_tail_size = {轴的父轴}_size % {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1tt2_tail_size)
// 参数：{轴}_loop_num
// 含义：本轴的父轴需要循环多少次本轴
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)
// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)
//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1tt2_loop_num)
// 参数：{轴}_aligned_size
// 含义：本轴对其后的大小
// 约束：仅Ascend IR表达了对齐时，才会生成该参数
// 计算公式：{轴}_aligned_size = ({轴}_size - 1) * ALIGN_SIZE / ALIGN_SIZE + ALIGN_SIZE
    TILING_DATA_FIELD_DEF(uint32_t, s1tt_size_aligned_size)
// 参数：{轴}_tail_size
// 含义：本轴的最后一次循环，需要循环多少次最内轴元素
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)
// 计算公式：{轴}_tail_size = {轴的父轴}_size % {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1tt_size_tail_size)
// 参数：{轴}_loop_num
// 含义：本轴的父轴需要循环多少次本轴
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)
// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)
//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1tt_size_loop_num)
// 参数：{轴}_aligned_size
// 含义：本轴对其后的大小
// 约束：仅Ascend IR表达了对齐时，才会生成该参数
// 计算公式：{轴}_aligned_size = ({轴}_size - 1) * ALIGN_SIZE / ALIGN_SIZE + ALIGN_SIZE
    TILING_DATA_FIELD_DEF(uint32_t, s2t_size_aligned_size)
// 参数：{轴}_tail_size
// 含义：本轴的最后一次循环，需要循环多少次最内轴元素
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)
// 计算公式：{轴}_tail_size = {轴的父轴}_size % {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s2t_size_tail_size)
// 参数：{轴}_loop_num
// 含义：本轴的父轴需要循环多少次本轴
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)
// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)
//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s2t_size_loop_num)
// 参数：{轴}_aligned_size
// 含义：本轴对其后的大小
// 约束：仅Ascend IR表达了对齐时，才会生成该参数
// 计算公式：{轴}_aligned_size = ({轴}_size - 1) * ALIGN_SIZE / ALIGN_SIZE + ALIGN_SIZE
    TILING_DATA_FIELD_DEF(uint32_t, s1t_size_aligned_size)
// 参数：{轴}_tail_size
// 含义：本轴的最后一次循环，需要循环多少次最内轴元素
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)
// 计算公式：{轴}_tail_size = {轴的父轴}_size % {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1t_size_tail_size)
// 参数：{轴}_loop_num
// 含义：本轴的父轴需要循环多少次本轴
// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)
// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)
//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size
    TILING_DATA_FIELD_DEF(uint32_t, s1t_size_loop_num)
// 参数：block_dim
// 含义：实际使用的aiv core核数
// 约束：所有场景均会生成该参数
// 计算公式：block_dim = 所有按照Block切分轴的loop_num的乘积（若未对Block切分，则为1）
    TILING_DATA_FIELD_DEF(uint32_t, block_dim)

  // definitions of GMSize
    TILING_DATA_FIELD_DEF(uint32_t, gm_size)
    TILING_DATA_FIELD_DEF(uint32_t, output0_total_size)
    TILING_DATA_FIELD_DEF(uint32_t, output0_single_core_size)
    TILING_DATA_FIELD_DEF(uint32_t, output1_total_size)
    TILING_DATA_FIELD_DEF(uint32_t, output1_single_core_size)

  // definitions of TilingKeyParms
    TILING_DATA_FIELD_DEF(uint32_t, tiling_key)


END_TILING_DATA_DEF
bool GetTiling(TilingData &tiling_data, int32_t tilingCaseId = -1);
} // namespace optiling
#endif

