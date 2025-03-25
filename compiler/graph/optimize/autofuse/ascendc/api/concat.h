#include "kernel_operator.h"

template <typename T, int dim_size>
struct ConcatParams {
  uint32_t shape[dim_size];
  uint32_t stride[dim_size];
  LocalTensor<T> tensor;
};

struct RowParam {
  uint32_t row_loop;
  uint32_t rows_cur_loop;
};

struct TransposeParams {
  struct RowParam row;
  uint32_t column_offset;  // 可以理解为按列拼接，当前处理到了哪一列
  uint32_t column_loop;
  uint32_t columns_cur_loop;
};

constexpr uint32_t kMergedDimNum = 2;
constexpr uint32_t kDataBlockSize = 32;
constexpr uint32_t kPerLoopRowSize = 16;
constexpr uint32_t kOneByte = 1;
constexpr uint32_t kTwoBytes = 2;
constexpr uint32_t kFourBytes = 4;
constexpr uint32_t kEightBytes = 8;
constexpr uint32_t kAddrListSize = 16;
constexpr uint32_t kFourBytesDataNumPerBlock = 8;
constexpr uint32_t kScalarTow = 2;

template <typename T, int dim_size>
inline __aicore__ void ConcatExtendColumnAligned(const ConcatParams<T, dim_size> &dst,
                                                 const ConcatParams<T, dim_size> &src,
                                                 const uint32_t &curr_column_cnt) {
  uint32_t row_cnt = src.shape[0];
  uint32_t colum_cnt = src.stride[0];  // padding对齐之后的行数
  for (size_t i = 0U; i < row_cnt; i++) {
    DataCopy(dst.tensor[i * dst.stride[0] + curr_column_cnt], src.tensor[i * colum_cnt], colum_cnt);
  }
  return;
}

template <typename T>
inline __aicore__ constexpr uint32_t CalcRepeatTimes(const uint32_t colums) {
  return (colums * sizeof(T) + kDataBlockSize - 1) / kDataBlockSize;
}

/* 获取第二次转置前的总列数（也是第一次转置后的总列数）,
 * 4字节和2字节都是16行转过来的，因此第一次转置之后的列宽是16,
 * 1字节虽然也是16行转过来的，但是只放了dst的低半部，高半部空闲，因此列宽是32；
 * 单位： sizeof(T)
 */
template <typename T>
inline __aicore__ constexpr uint32_t GetTotalColums() {
  constexpr uint32_t kOneByteTotalColums = 32;
  constexpr uint32_t kTwoOrFourBytesTotalColums = 16;

  if (sizeof(T) == kOneByte) {
    return kOneByteTotalColums;
  } else {
    return kTwoOrFourBytesTotalColums;
  }
}

/* 第二次转置回来的列对齐数，
 * 4字节dst0和dst1是连续的，在同一行，是16个数对齐
 * 2字节dst0独占一行，是16个数对齐；
 * 1字节dst0分高半部和低半部独占一行，是32个数对齐
 * 单位： sizeof(T)
 */
template <typename T>
inline __aicore__ constexpr uint32_t GetColumnAlign() {
  constexpr uint32_t kOneByteAlign = 32;
  constexpr uint32_t kTwoOrFourBytesAlign = 16;

  if (sizeof(T) == kOneByte) {
    return kOneByteAlign;
  } else {
    return kTwoOrFourBytesAlign;
  }
}

template <typename T>
inline __aicore__ uint64_t CalcDstLocalList(LocalTensor<T> &tmp_buf, uint32_t dst_offset, const uint32_t dst_width,
                                            int index) {
  if (sizeof(T) == kFourBytes) {
    if (index % 2 == 0) {
      return (uint64_t)(tmp_buf[dst_offset + index / 2 * dst_width].GetPhyAddr());
    } else {
      return (uint64_t)(tmp_buf[dst_offset + index / 2 * dst_width + kFourBytesDataNumPerBlock].GetPhyAddr());
    }
  }

  return (uint64_t)(tmp_buf[dst_offset + index * dst_width].GetPhyAddr());
}

/* 4字节一次转16*8，2字节一次转16*16，因此都是16个datablock，
 * 1字节转一个半部跳一个半部，因此dst间隔32*32,因此是32个datablock，
 * 单位是datablock
 */
template <typename T>
inline __aicore__ constexpr uint32_t GetFirstTransDstRepStride() {
  constexpr uint32_t kOneByteRepStride = 32;
  constexpr uint32_t kTwoOrFourBytesRepStride = 16;

  if (sizeof(T) == kOneByte) {
    return kOneByteRepStride;
  } else {
    return kTwoOrFourBytesRepStride;
  }
}

template <typename T>
inline __aicore__ constexpr uint32_t GetSecondTransSrcRepStride() {
  constexpr uint32_t kOneByteRepStride = 32;
  constexpr uint32_t kTwoBytesRepStride = 16;
  constexpr uint32_t kFourBytesRepStride = 32;

  if (sizeof(T) == kOneByte) {
    return kOneByteRepStride;
  } else if (sizeof(T) == kTwoBytes) {
    return kTwoBytesRepStride;
  } else {
    return kFourBytesRepStride;
  }
}

template <typename T>
inline __aicore__ constexpr uint32_t GetSecondTransDstRepStride() {
  constexpr uint32_t kOneByteRepStride = 1;
  constexpr uint32_t kTwoBytesRepStride = 1;
  constexpr uint32_t kFourBytesRepStride = 2;

  if (sizeof(T) == kOneByte) {
    return kOneByteRepStride;
  } else if (sizeof(T) == kTwoBytes) {
    return kTwoBytesRepStride;
  } else {
    return kFourBytesRepStride;
  }
}

template <typename T>
inline __aicore__ void FirstTransposeMatrix(LocalTensor<T> &tmp_buf1,   // 用于拼接转置的临时buff
                                            const LocalTensor<T> &src,  // 拼接的输入
                                            const struct TransposeParams &trans_para,
                                            uint32_t cur_row_cnt,  // 临时buff拼接的起始列索引
                                            uint32_t stride) {  // padding对齐之后，一行的数据个数，单位sizeof(T)
  AscendC::TransDataTo5HDParams transDataParams;
  transDataParams.srcHighHalf = false;
  transDataParams.dstHighHalf = false;
  const uint32_t repeat_times = CalcRepeatTimes<T>(trans_para.columns_cur_loop);
  transDataParams.repeatTimes = repeat_times;

  if (repeat_times == 1) {
    transDataParams.srcRepStride = 0;
    transDataParams.dstRepStride = 0;
  } else {
    transDataParams.srcRepStride = 1;  // 单位是datablock
    transDataParams.dstRepStride = GetFirstTransDstRepStride<T>();
  }

  // 单位datablock
  uint64_t dst_local_list[kAddrListSize];
  uint64_t src_local_list[kAddrListSize];

  // 原始输入padding对齐之后，一行的数据个数，单位sizeof(T)
  const uint32_t src_width = stride;
  constexpr uint32_t dst_width = GetTotalColums<T>();
  const uint32_t src_offset = trans_para.row.row_loop * (kPerLoopRowSize * src_width) + trans_para.column_offset;
  uint32_t dst_offset = cur_row_cnt * dst_width;

  for (int i = 0; i < kAddrListSize; i++) {
    const uint32_t src_id =
        (i < trans_para.row.rows_cur_loop) ? i : trans_para.row.rows_cur_loop - 1;  // first轴尾块场景
    src_local_list[i] = (uint64_t)(src[src_offset + src_id * src_width].GetPhyAddr());
    dst_local_list[i] = CalcDstLocalList(tmp_buf1, dst_offset, dst_width, i);
  }
  AscendC::TransDataTo5HD<T>(dst_local_list, src_local_list, transDataParams);

  // 单字节分两次转，第二次转src的高半部
  if (sizeof(T) == kOneByte) {
    transDataParams.srcHighHalf = true;
    dst_offset += kPerLoopRowSize * GetTotalColums<T>();
    for (int i = 0; i < kAddrListSize; i++) {
      dst_local_list[i] = (uint64_t)(tmp_buf1[dst_offset + i * dst_width].GetPhyAddr());
    }
    AscendC::TransDataTo5HD<T>(dst_local_list, src_local_list, transDataParams);
  }
}

template <typename T>
inline __aicore__ void SecondTransposeMatrix(
    LocalTensor<T> &tmp_buf2,        // 用于存放二次转置结果的临时buff
    const LocalTensor<T> &tmp_buf1,  // 存放了两个输入第一次转置拼接结果的临时buff
    uint32_t total_columns,             // 矩阵的列数
    uint32_t total_rows,
    uint32_t src_offset,
    uint32_t dst_offset,
    uint32_t dst_width,
    bool is_second = false) {
  AscendC::TransDataTo5HDParams transDataParams;
  transDataParams.srcHighHalf = false;
  transDataParams.dstHighHalf = false;
  // 单字节场景，低半部和高半部交替着放
  if (sizeof(T) == kOneByte) {
    if (is_second) {
      transDataParams.dstHighHalf = true;
      transDataParams.repeatTimes = (total_rows + 15) >> 5; // 计算2次转置次数的时候先减掉16行
    } else {
      transDataParams.repeatTimes = (total_rows + 31) >> 5; // 1次转置repeat是行向32对齐之后，取32的倍数
    }
  } else {
    transDataParams.repeatTimes = (total_rows + 15) >> 4; // 行向16对齐之后，取16的倍数
  }

  if (transDataParams.repeatTimes == 1) {
    transDataParams.srcRepStride = 0;
    transDataParams.dstRepStride = 0;
  } else {
    transDataParams.srcRepStride = GetSecondTransSrcRepStride<T>();
    transDataParams.dstRepStride = GetSecondTransDstRepStride<T>();
  }

  uint64_t dst_local_list[kAddrListSize];
  uint64_t src_local_list[kAddrListSize];
  constexpr uint32_t src_width = GetTotalColums<T>();

  for (int i = 0; i < kAddrListSize; i++) {
    src_local_list[i] = (uint64_t)(tmp_buf1[src_offset + i * src_width].GetPhyAddr());
    dst_local_list[i] = CalcDstLocalList(tmp_buf2, dst_offset, dst_width, i);
  }

  AscendC::TransDataTo5HD<T>(dst_local_list, src_local_list, transDataParams);
}

// 列太大时需要拆分列，该函数返回不同的数据类型下，一次循环能处理的最大列数
template <typename T>
inline __aicore__ constexpr uint32_t GetMaxColumPerLoop() {
  constexpr uint32_t one_byte_max_columns = 128;
  constexpr uint32_t two_bytes_max_columns = 112;
  constexpr uint32_t four_bytes_max_columns = 48;

  if (sizeof(T) == kOneByte) {
    return one_byte_max_columns;
  } else if (sizeof(T) == kTwoBytes) {
    return two_bytes_max_columns;
  } else {
    return four_bytes_max_columns;
  }
}

// 和GetColumAlign相比，4字节存在差异，对4字节来说，转置回来的列数虽然是16对齐的，但只要按8对齐拷贝就可以了
template <typename T>
inline __aicore__ constexpr uint32_t GetColumnCopiedAlign() {
  constexpr uint32_t kOneByteAlign = 32;
  constexpr uint32_t kTwoBytesAlign = 16;
  constexpr uint32_t kFourBytesAlign = 8;

  if (sizeof(T) == kOneByte) {
    return kOneByteAlign;
  } else if (sizeof(T) == kTwoBytes) {
    return kTwoBytesAlign;
  } else {
    return kFourBytesAlign;
  }
}

template <typename T, int dim_size>
inline __aicore__ void Concat16MultipleColumns(const ConcatParams<T, dim_size> &dst,
                                               const ConcatParams<T, dim_size> &src, const uint32_t curr_column_cnt,
                                               LocalTensor<uint8_t> &tmp_buf,
                                               const struct TransposeParams &trans_para) {
  // 1.第一次转置拼接
  uint32_t column_align_cnt = (curr_column_cnt * sizeof(T) / kDataBlockSize) * (kDataBlockSize / sizeof(T));
  uint32_t col_not_align_cnt = curr_column_cnt - column_align_cnt;
  LocalTensor<T> tmp_buf1 = tmp_buf.ReinterpretCast<T>();
  constexpr uint32_t max_columns = GetMaxColumPerLoop<T>();

  // dst上非32B对齐的部分和后续的输入做转置拼接
  TransposeParams trans_param = trans_para;
  trans_param.column_offset = column_align_cnt;
  trans_param.columns_cur_loop = col_not_align_cnt;
  FirstTransposeMatrix(tmp_buf1, dst.tensor, trans_param, 0, dst.stride[0]);
  trans_param.column_offset = trans_para.column_loop * max_columns;
  trans_param.columns_cur_loop = trans_para.columns_cur_loop;
  FirstTransposeMatrix(tmp_buf1, src.tensor, trans_param, col_not_align_cnt, src.stride[0]);

  // 2.第二次转置回来,转置策略为竖着取横着放，尽量增大repeat
  uint32_t row_cnt = col_not_align_cnt + trans_para.columns_cur_loop;  // 第二次转置前的总行数
  constexpr uint32_t column_cnt = GetTotalColums<T>();                 // 第二次转置前的总列数
  LocalTensor<T> tmp_buf2 = tmp_buf1[column_cnt * row_cnt];
  constexpr uint32_t align = GetColumnAlign<T>();
  uint32_t dst_width = (row_cnt + align - 1) / align * align;
  SecondTransposeMatrix(tmp_buf2, tmp_buf1, column_cnt,  row_cnt, 0, 0, dst_width);
  if (sizeof(T) == kFourBytes) {
    /* src_offset是8: 2次转置相比于1次转置，src向右移了一个datablock因此是8，
    dst_width是dst_width << 3：偏移是8*dst_width */
    SecondTransposeMatrix(tmp_buf2, tmp_buf1, column_cnt, row_cnt,
      8, dst_width << 3, dst_width, true);
  } else if (sizeof(T) == kOneByte) {
    // src_offset是16*32: 2次转置从第2个16行开始，一行是32个数，因此偏移是16*32
    SecondTransposeMatrix(tmp_buf2, tmp_buf1, column_cnt, row_cnt,
      16*32, 0, dst_width, true);
  } else {
  }

  // 3.拼接回dst
  constexpr uint32_t column_align = GetColumnAlign<T>();
  // 第二次转置之后的列数
  uint32_t final_column_cnt = ((row_cnt + column_align - 1) / column_align) * column_align;
  constexpr uint32_t copied_align = GetColumnCopiedAlign<T>();
  // 需要拷贝的列数
  uint32_t column_copied = ((row_cnt + copied_align - 1) / copied_align) * copied_align;
  for (int k = 0; k < trans_para.row.rows_cur_loop; k++) {
    DataCopy(
        dst.tensor[kPerLoopRowSize * trans_para.row.row_loop * dst.stride[0] + k * dst.stride[0] + column_align_cnt],
        tmp_buf2[k * final_column_cnt], column_copied);
  }
}

template <typename T, int dim_size>
inline __aicore__ void Concat16RowsNotAligned(const ConcatParams<T, dim_size> &dst,
                                              const ConcatParams<T, dim_size> &src, const uint32_t &curr_column_cnt,
                                              LocalTensor<uint8_t> &tmp_buf, const struct RowParam &row) {
  constexpr uint32_t max_columns = GetMaxColumPerLoop<T>();
  uint32_t curr_column_offset = curr_column_cnt;
  struct TransposeParams trans_para;

  uint32_t max_column_loop = src.shape[1] / max_columns;
  trans_para.row.row_loop = row.row_loop;
  trans_para.row.rows_cur_loop = row.rows_cur_loop;
  // 列太大时，tmpbuf放不下，需要拆分列
  for (uint32_t column_loop = 0; column_loop < max_column_loop; column_loop++) {
    trans_para.column_loop = column_loop;
    trans_para.columns_cur_loop = max_columns;
    Concat16MultipleColumns(dst, src, curr_column_offset, tmp_buf, trans_para);
    curr_column_offset += max_columns;
  }

  uint32_t remainder = src.shape[1] % max_columns;
  if (remainder != 0) {
    trans_para.column_loop = max_column_loop;
    trans_para.columns_cur_loop = remainder;
    Concat16MultipleColumns(dst, src, curr_column_offset, tmp_buf, trans_para);
    curr_column_offset += max_columns;
  }
}

template <typename T, int dim_size>
inline __aicore__ void ConcatExtendColumnNotAligned(const ConcatParams<T, dim_size> &dst,
                                                    const ConcatParams<T, dim_size> &src,
                                                    const uint32_t &curr_column_cnt, LocalTensor<uint8_t> &tmp_buf) {
  uint32_t row_cnt = src.shape[0];
  struct RowParam row;
  uint32_t max_row_loop = row_cnt / kPerLoopRowSize;
  // 一次处理16行
  for (int i = 0; i < max_row_loop; i++) {
    row.row_loop = i;
    row.rows_cur_loop = kPerLoopRowSize;
    Concat16RowsNotAligned(dst, src, curr_column_cnt, tmp_buf, row);
  }

  // 末尾不是16行对齐
  uint32_t remainder = row_cnt % kPerLoopRowSize;
  if (remainder != 0) {
    row.row_loop = max_row_loop;
    row.rows_cur_loop = remainder;
    Concat16RowsNotAligned(dst, src, curr_column_cnt, tmp_buf, row);
  }

  return;
}

// concat dim前边的所有轴合成一根轴，concat dim及后边的轴合成一根轴
template <typename T, int dim_size, int input_num>
inline __aicore__ void MergeAxis(const ConcatParams<T, dim_size> &dst, const ConcatParams<T, dim_size> srcs[input_num],
                                 const uint32_t concat_dim, ConcatParams<T, kMergedDimNum> &merge_dst,
                                 ConcatParams<T, kMergedDimNum> *merge_srcs) {
  merge_dst.shape[0] = 1;
  merge_dst.stride[0] = dst.stride[concat_dim - 1];
  merge_dst.shape[1] = 1;
  merge_dst.stride[1] = 1;
  merge_dst.tensor = dst.tensor;
  for (int i = 0; i < dim_size; i++) {
    if (i < concat_dim) {
      merge_dst.shape[0] = merge_dst.shape[0] * dst.shape[i];
    } else {
      merge_dst.shape[1] = merge_dst.shape[1] * dst.shape[i];
    }
  }

  for (int i = 0; i < input_num; i++) {
    merge_srcs[i].shape[0] = 1;
    merge_srcs[i].stride[0] = srcs[i].stride[concat_dim - 1];
    if (concat_dim != dim_size - 1) {
      merge_srcs[i].shape[1] = srcs[i].stride[dim_size - 2];
    } else {
      merge_srcs[i].shape[1] = srcs[i].shape[dim_size - 1];
    }
    merge_srcs[i].stride[1] = 1;
    merge_srcs[i].tensor = srcs[i].tensor;
    for (int j = 0; j < dim_size; j++) {
      if (j < concat_dim) {
        merge_srcs[i].shape[0] = merge_srcs[i].shape[0] * srcs[i].shape[j];
      } else if (j < dim_size - 1) {
        merge_srcs[i].shape[1] = merge_srcs[i].shape[1] * srcs[i].shape[j];
      }
    }
  }
}

template <typename T>
inline __aicore__ void ConcatParamsMapToFourBytes(ConcatParams<int32_t, kMergedDimNum> &dst,
                                                  const ConcatParams<T, kMergedDimNum> src) {
  dst.shape[0] = src.shape[0];
  dst.shape[1] = src.shape[1] * kScalarTow;
  dst.stride[0] = src.stride[0] * kScalarTow;
  dst.stride[1] = src.stride[1];
  dst.tensor = src.tensor.template ReinterpretCast<int32_t>();
}

template <typename T, int dimSize>
inline __aicore__ void ConcatExtendProcess(const ConcatParams<T, dimSize> &dst, const ConcatParams<T, dimSize> &src,
                                           uint32_t &currColumnCnt, LocalTensor<uint8_t> &tmpBuf) {
  if (((currColumnCnt * sizeof(T)) % kDataBlockSize) == 0) {
    // 如果dst是32字节对齐的,直接DataCopy拼接，不需要转置
    ConcatExtendColumnAligned<T, kMergedDimNum>(dst, src, currColumnCnt);
  } else {
    // 如果dst不是32字节对齐的，取dst尾部非32字节对齐的部分和输入做转置拼接
    ConcatExtendColumnNotAligned<T, kMergedDimNum>(dst, src, currColumnCnt, tmpBuf);
  }
  currColumnCnt += src.shape[1];
}

template <typename T, int dimSize, int inputNum>
inline __aicore__ void ConcatExtend(const ConcatParams<T, dimSize> &dst, const ConcatParams<T, dimSize> srcs[inputNum],
                                    const uint32_t concatDim, LocalTensor<uint8_t> &tmpBuf) {
  if (inputNum == 0U) {
    ASSERT(false && "ConcatExtend input srcs is empty.");
    return;
  }
  ASSERT(((sizeof(T) == kOneByte) || (sizeof(T) == kTwoBytes) || (sizeof(T) == kFourBytes) ||
    (sizeof(T) == kEightBytes)) && "ConcatExtend data type is not support.");

  if (concatDim == 0U) {
    // 首轴concat不使用api方式实现
    ASSERT(false && "ConcatExtend axis 0 is not support.");
  } else {
    ConcatParams<T, kMergedDimNum> mergedDst{};
    ConcatParams<T, kMergedDimNum> mergedSrcs[inputNum]{};
    ConcatParams<int32_t, kMergedDimNum> mergedDstFourBytes{};
    ConcatParams<int32_t, kMergedDimNum> mergedSrcsFourBytes[inputNum]{};

    // 合轴
    MergeAxis<T, dimSize, inputNum>(dst, srcs, concatDim, mergedDst, &mergedSrcs[0]);

    uint32_t currColumnCnt = 0;  // 当前拼接的总列数
    if (sizeof(T) == kEightBytes) {
      ConcatParamsMapToFourBytes(mergedDstFourBytes, mergedDst);
      for (int i = 0; i < inputNum; i++) {
        ConcatParamsMapToFourBytes(mergedSrcsFourBytes[i], mergedSrcs[i]);
        ConcatExtendProcess<int32_t, kMergedDimNum>(mergedDstFourBytes, mergedSrcsFourBytes[i], currColumnCnt, tmpBuf);
      }
    } else {
      for (int i = 0; i < inputNum; i++) {
        ConcatExtendProcess(mergedDst, mergedSrcs[i], currColumnCnt, tmpBuf);
      }
    }
  }

  return;
}
