#include "kernel_operator.h"

const half half_neg_inf_num = -0x7c00;
constexpr int16_t half_sign_mask = 0x7fff;
constexpr int one_repeat_calc_size = ONE_REPEAT_BYTE_SIZE / sizeof(half);

inline __aicore__ void init_local_tensor(LocalTensor<uint8_t> &tmp_buf, LocalTensor<int16_t> &sign_mask,
                                         LocalTensor<half> &half_isnan) {
    uint32_t offset = 0;

    sign_mask = tmp_buf[offset].template ReinterpretCast<int16_t>();
    sign_mask.SetSize(ONE_BLK_SIZE / sizeof(int16_t));
    offset += ONE_BLK_SIZE;
    Duplicate(sign_mask[0], half_sign_mask, ONE_BLK_SIZE / sizeof(int16_t));

    half_isnan = tmp_buf[offset].template ReinterpretCast<half>();
    half_isnan.SetSize((tmp_buf.GetSize() - offset) / sizeof(half));
}

inline __aicore__ void do_isnan(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<half> &half_isnan,
                                const int calc_size, const int calCount) {
    Adds(half_isnan[0], half_isnan[0], half_neg_inf_num, calCount);
    Mins(half_isnan[0], half_isnan[0], static_cast<half>(1.0), calCount);
    Maxs(half_isnan[0], half_isnan[0], static_cast<half>(0.0), calCount);
    Cast(dst[calc_size], half_isnan[0], RoundMode::CAST_NONE, calCount);
}

template<typename T>
inline __aicore__ void IsnanExtend(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<T> &src,
                                   const uint32_t size, LocalTensor<uint8_t> &tmp_buf) {
    // Init local tensor from tmp_buf
    LocalTensor<int16_t> sign_mask;
    LocalTensor<half> half_isnan;
    init_local_tensor(tmp_buf, sign_mask, half_isnan);

    // Prepare binary repeat params for and operation
    BinaryRepeatParams and_repeat;
    and_repeat.blockNumber = size / (ONE_BLK_SIZE / sizeof(int16_t));
    and_repeat.src0BlkStride = 0;
    and_repeat.src0RepStride = 0;
    int calc_size = 0;

    // Calc when size > max_repeat
    int max_repeat = half_isnan.GetSize() / (ONE_REPEAT_BYTE_SIZE / sizeof(half));
    max_repeat = max_repeat > MAX_REPEAT_NUM ? MAX_REPEAT_NUM : max_repeat;
    const int max_repeat_calc_size = max_repeat * ONE_REPEAT_BYTE_SIZE / sizeof(half);
    for (; calc_size + max_repeat_calc_size < size; calc_size += max_repeat_calc_size) {
        LocalTensor<int16_t> int_and_dst = half_isnan.ReinterpretCast<int16_t>();
        if constexpr (std::is_same_v<T, float>) {
            Cast(half_isnan[0], src[calc_size], RoundMode::CAST_ODD, max_repeat_calc_size);
            And(int_and_dst[0], sign_mask[0], int_and_dst[0], ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), max_repeat,
                and_repeat);
        } else {
            LocalTensor<int16_t> int_and_src = src.template ReinterpretCast<int16_t>();
            And(int_and_dst[0], sign_mask[0], int_and_src[calc_size], ONE_REPEAT_BYTE_SIZE / sizeof(int16_t),
                max_repeat, and_repeat);
        }
        do_isnan(dst, half_isnan, calc_size, max_repeat_calc_size);
    }

    // Calc max_repeat > size > one_repeat
    if (calc_size + one_repeat_calc_size <= size) {
        int repeat = (size - calc_size) / one_repeat_calc_size;
        LocalTensor<int16_t> int_and_dst = half_isnan.ReinterpretCast<int16_t>();
        if constexpr (std::is_same_v<T, float>) {
            Cast(half_isnan[0], src[calc_size], RoundMode::CAST_ODD, repeat * one_repeat_calc_size);
            And(int_and_dst[0], sign_mask[0], int_and_dst[0], ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), repeat,
                and_repeat);
        } else {
            LocalTensor<int16_t> int_and_src = src.template ReinterpretCast<int16_t>();
            And(int_and_dst[0], sign_mask[0], int_and_src[calc_size], ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), repeat,
                and_repeat);
        }
        do_isnan(dst, half_isnan, calc_size, repeat * one_repeat_calc_size);
        calc_size += repeat * one_repeat_calc_size;
    }

    // Calc when one_repeat > size
    if (calc_size < size) {
        and_repeat.blockNumber = (size - calc_size + ONE_BLK_SIZE / sizeof(int16_t) - 1) / (
                                     ONE_BLK_SIZE / sizeof(int16_t));
        LocalTensor<int16_t> int_and_dst = half_isnan.ReinterpretCast<int16_t>();
        if constexpr (std::is_same_v<T, float>) {
            Cast(half_isnan[0], src[calc_size], RoundMode::CAST_ODD, size - calc_size);
            And(int_and_dst[0], sign_mask[0], int_and_dst[0], and_repeat.blockNumber * (ONE_BLK_SIZE / sizeof(int16_t)),
                1, and_repeat);
        } else {
            LocalTensor<int16_t> int_and_src = src.template ReinterpretCast<int16_t>();
            And(int_and_dst[0], sign_mask[0], int_and_src[calc_size],
                and_repeat.blockNumber * (ONE_BLK_SIZE / sizeof(int16_t)), 1, and_repeat);
        }
        do_isnan(dst, half_isnan, calc_size, size - calc_size);
    }
}

