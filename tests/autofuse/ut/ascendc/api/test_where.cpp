/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * test_where.cpp
 */

#include <cmath>
#include "gtest/gtest.h"
#include "test_api_utils.h"
#include "tikicpulib.h"
#include "utils.h" #noqa
#include "duplicate.h" #noqa
#include "where.h"

using namespace AscendC;

namespace ge {
template <typename T>
struct WhereInputParam {
  T *y{};
  uint8_t *x1{};
  T *x2{};
  T *x3{};
  T *exp{};
  uint32_t size{};
  uint32_t x2_size{};
  uint32_t x3_size{};
};

class TestApiWhereUT : public testing::Test {
 protected:
  template <typename T>
  static void CreateInput(WhereInputParam<T> &param) {
    // 构造测试输入和预期结果
    param.y = (T *)AscendC::GmAlloc(sizeof(T) * param.size);
    param.x1 = (uint8_t *)AscendC::GmAlloc(sizeof(uint8_t) * param.size);
    param.x2 = (T *)AscendC::GmAlloc(sizeof(T) * param.x2_size);
    param.x3 = (T *)AscendC::GmAlloc(sizeof(T) * param.x3_size);
    param.exp = (T *)AscendC::GmAlloc(sizeof(T) * param.size);
    int mask_value_range = 2;
    int input_value_range = 20000;
    int input_offset = 2;
    for (int i = 0; i < param.size; i++) {
      param.x1[i] = static_cast<uint8_t>(i % mask_value_range);
      if (i == 0 || param.x2_size > 1) {
        param.x2[i] = static_cast<T>((i + input_offset) % input_value_range);
        if constexpr (std::is_same_v<T, int64_t>) {
          param.x2[i] += 20000001;
        }
      }
      if (i == 0 || param.x3_size > 1) {
        param.x3[i] = static_cast<T>(-((i + input_offset) % input_value_range));
        if constexpr (std::is_same_v<T, int64_t>) {
          param.x3[i] -= 20000001;
        }
      }
      uint32_t x2_index = param.x2_size > 1 ? i : 0;
      uint32_t x3_index = param.x3_size > 1 ? i : 0;
      param.exp[i] = param.x1[i] == 1 ? param.x2[x2_index] : param.x3[x3_index];
    }
  }

  template <typename T>
  static uint32_t Valid(WhereInputParam<T> &param) {
    uint32_t diff_count = 0;
    for (uint32_t i = 0; i < param.size; i++) {
      if (!DefaultCompare(param.y[i], param.exp[i])) {
        diff_count++;
      }
    }
    return diff_count;
  }

  template <typename T>
  static void InvokeKernel(WhereInputParam<T> &param) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> x1buf, x2buf, x3buf, ybuf, tmp;
    tpipe.InitBuffer(x1buf, sizeof(uint8_t) * param.size);
    tpipe.InitBuffer(x2buf, sizeof(T) * param.x2_size);
    tpipe.InitBuffer(x3buf, sizeof(T) * param.x3_size);
    tpipe.InitBuffer(ybuf, sizeof(T) * param.size);
    tpipe.InitBuffer(tmp, TMP_UB_SIZE);

    LocalTensor<uint8_t> l_x1 = x1buf.Get<uint8_t>();
    LocalTensor<T> l_x2 = x2buf.Get<T>();
    LocalTensor<T> l_x3 = x3buf.Get<T>();
    LocalTensor<T> l_y = ybuf.Get<T>();
    LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();

    GmToUb<uint8_t>(l_x1, param.x1, param.size);
    GmToUb(l_x2, param.x2, param.x2_size);
    GmToUb(l_x3, param.x3, param.x3_size);
    GmToUb(l_y, param.y, param.size);

    if (param.x2_size == 1 && param.x3_size == 1) {
      Where(l_y, l_x1, (T)param.x2[0], (T)param.x3[0], param.size, l_tmp);
    } else if (param.x2_size == 1) {
      Where(l_y, l_x1, (T)param.x2[0], l_x3, param.size, l_tmp);
    } else if (param.x3_size == 1) {
      Where(l_y, l_x1, l_x2, (T)param.x3[0], param.size, l_tmp);
    } else {
      Where(l_y, l_x1, l_x2, l_x3, param.size, l_tmp);
    }

    UbToGm(param.y, l_y, param.size);
  }

  template <typename T>
  static void WhereTest(uint32_t size, uint32_t x2_size = 0, uint32_t x3_size = 0) {
    WhereInputParam<T> param{};
    param.size = size;
    param.x2_size = x2_size == 0 ? size : x2_size;
    param.x3_size = x3_size == 0 ? size : x3_size;

    CreateInput(param);

    // 构造Api调用函数
    auto kernel = [&param]() { InvokeKernel<T>(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = Valid(param);
    EXPECT_EQ(diff_count, 0);
  }
};

// 场景1
TEST_F(TestApiWhereUT, Where_X2S_X3S_float) {
  WhereTest<float>(ONE_BLK_SIZE / sizeof(float), 1, 1);
  WhereTest<float>(ONE_REPEAT_BYTE_SIZE / sizeof(float), 1, 1);
  WhereTest<float>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(float), 1, 1);
  WhereTest<float>((ONE_BLK_SIZE - sizeof(float)) / sizeof(float), 1, 1);
  WhereTest<float>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float), 1, 1);
  WhereTest<float>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float), 1, 1);
  WhereTest<float>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                    (ONE_BLK_SIZE - sizeof(float))) /
                       sizeof(float),
                   1, 1);
}
TEST_F(TestApiWhereUT, Where_X2S_X3S_half) {
  WhereTest<half>(ONE_BLK_SIZE / sizeof(half), 1, 1);
  WhereTest<half>(ONE_REPEAT_BYTE_SIZE / sizeof(half), 1, 1);
  WhereTest<half>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(half), 1, 1);
  WhereTest<half>((ONE_BLK_SIZE - sizeof(half)) / sizeof(half), 1, 1);
  WhereTest<half>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(half), 1, 1);
  WhereTest<half>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(half), 1, 1);
  WhereTest<half>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                   (ONE_BLK_SIZE - sizeof(half))) /
                      sizeof(half),
                  1, 1);
}
TEST_F(TestApiWhereUT, Where_X2S_X3S_int64) {
  WhereTest<int64_t>(ONE_BLK_SIZE / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>((ONE_BLK_SIZE - sizeof(int64_t)) / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int64_t), 1, 1);
  WhereTest<int64_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int64_t))) /
                         sizeof(int64_t),
                     1, 1);
}
TEST_F(TestApiWhereUT, Where_X2S_X3S_int32) {
  WhereTest<int32_t>(ONE_BLK_SIZE / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>((ONE_BLK_SIZE - sizeof(int32_t)) / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1, 1);
  WhereTest<int32_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int32_t))) /
                         sizeof(int32_t),
                     1, 1);
}
TEST_F(TestApiWhereUT, Where_X2S_X3S_int16) {
  WhereTest<int16_t>(ONE_BLK_SIZE / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>((ONE_BLK_SIZE - sizeof(int16_t)) / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int16_t), 1, 1);
  WhereTest<int16_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int16_t))) /
                         sizeof(int16_t),
                     1, 1);
}

// 场景2
TEST_F(TestApiWhereUT, Where_X2S_float) {
  WhereTest<float>(ONE_BLK_SIZE / sizeof(float), 1);
  WhereTest<float>(ONE_REPEAT_BYTE_SIZE / sizeof(float), 1);
  WhereTest<float>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(float), 1);
  WhereTest<float>((ONE_BLK_SIZE - sizeof(float)) / sizeof(float), 1);
  WhereTest<float>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float), 1);
  WhereTest<float>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float), 1);
  WhereTest<float>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                    (ONE_BLK_SIZE - sizeof(float))) /
                       sizeof(float),
                   1);
}
TEST_F(TestApiWhereUT, Where_X2S_half) {
  WhereTest<half>(ONE_BLK_SIZE / sizeof(half), 1);
  WhereTest<half>(ONE_REPEAT_BYTE_SIZE / sizeof(half), 1);
  WhereTest<half>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(half), 1);
  WhereTest<half>((ONE_BLK_SIZE - sizeof(half)) / sizeof(half), 1);
  WhereTest<half>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(half), 1);
  WhereTest<half>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(half), 1);
  WhereTest<half>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                   (ONE_BLK_SIZE - sizeof(half))) /
                      sizeof(half),
                  1);
}
TEST_F(TestApiWhereUT, Where_X2S_int64) {
  WhereTest<int64_t>(ONE_BLK_SIZE / sizeof(int64_t), 1);
  WhereTest<int64_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1);
  WhereTest<int64_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1);
  WhereTest<int64_t>((ONE_BLK_SIZE - sizeof(int64_t)) / sizeof(int64_t), 1);
  WhereTest<int64_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 1);
  WhereTest<int64_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int64_t), 1);
  WhereTest<int64_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int64_t))) /
                         sizeof(int64_t),
                     1);
}
TEST_F(TestApiWhereUT, Where_X2S_int32) {
  WhereTest<int32_t>(ONE_BLK_SIZE / sizeof(int32_t), 1);
  WhereTest<int32_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1);
  WhereTest<int32_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1);
  WhereTest<int32_t>((ONE_BLK_SIZE - sizeof(int32_t)) / sizeof(int32_t), 1);
  WhereTest<int32_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int32_t), 1);
  WhereTest<int32_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 1);
  WhereTest<int32_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int32_t))) /
                         sizeof(int32_t),
                     1);
}
TEST_F(TestApiWhereUT, Where_X2S_int16) {
  WhereTest<int16_t>(ONE_BLK_SIZE / sizeof(int16_t), 1);
  WhereTest<int16_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1);
  WhereTest<int16_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1);
  WhereTest<int16_t>((ONE_BLK_SIZE - sizeof(int16_t)) / sizeof(int16_t), 1);
  WhereTest<int16_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 1);
  WhereTest<int16_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int16_t), 1);
  WhereTest<int16_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int16_t))) /
                         sizeof(int16_t),
                     1);
}

// 场景3
TEST_F(TestApiWhereUT, Where_X3S_float) {
  WhereTest<float>(ONE_BLK_SIZE / sizeof(float), 0, 1);
  WhereTest<float>(ONE_REPEAT_BYTE_SIZE / sizeof(float), 0, 1);
  WhereTest<float>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(float), 0, 1);
  WhereTest<float>((ONE_BLK_SIZE - sizeof(float)) / sizeof(float), 0, 1);
  WhereTest<float>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float), 0, 1);
  WhereTest<float>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float), 0, 1);
  WhereTest<float>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                    (ONE_BLK_SIZE - sizeof(float))) /
                       sizeof(float),
                   0, 1);
}
TEST_F(TestApiWhereUT, Where_X3S_half) {
  WhereTest<half>(ONE_BLK_SIZE / sizeof(half), 0, 1);
  WhereTest<half>(ONE_REPEAT_BYTE_SIZE / sizeof(half), 0, 1);
  WhereTest<half>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(half), 0, 1);
  WhereTest<half>((ONE_BLK_SIZE - sizeof(half)) / sizeof(half), 0, 1);
  WhereTest<half>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(half), 0, 1);
  WhereTest<half>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(half), 0, 1);
  WhereTest<half>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                   (ONE_BLK_SIZE - sizeof(half))) /
                      sizeof(half),
                  0, 1);
}
TEST_F(TestApiWhereUT, Where_X3S_int64) {
  WhereTest<int64_t>(ONE_BLK_SIZE / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>((ONE_BLK_SIZE - sizeof(int64_t)) / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int64_t), 0, 1);
  WhereTest<int64_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int64_t))) /
                         sizeof(int64_t),
                     0, 1);
}
TEST_F(TestApiWhereUT, Where_X3S_int32) {
  WhereTest<int32_t>(ONE_BLK_SIZE / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>((ONE_BLK_SIZE - sizeof(int32_t)) / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t), 0, 1);
  WhereTest<int32_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int32_t))) /
                         sizeof(int32_t),
                     0, 1);
}
TEST_F(TestApiWhereUT, Where_X3S_int16) {
  WhereTest<int16_t>(ONE_BLK_SIZE / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>((ONE_BLK_SIZE - sizeof(int16_t)) / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int16_t), 0, 1);
  WhereTest<int16_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                      (ONE_BLK_SIZE - sizeof(int16_t))) /
                         sizeof(int16_t),
                     0, 1);
}

// 场景4
TEST_F(TestApiWhereUT, Where_float) {
  WhereTest<float>(ONE_BLK_SIZE / sizeof(float));
  WhereTest<float>(ONE_REPEAT_BYTE_SIZE / sizeof(float));
  WhereTest<float>((ONE_BLK_SIZE - sizeof(float)) / sizeof(float));
  WhereTest<float>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float));
  // todo 因输入多，总buffer不够，导致用例无法执行
  //  WhereTest<float>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(float));
  //  WhereTest<float>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float));
  //  WhereTest<float>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
  //                    (ONE_BLK_SIZE - sizeof(float))) /
  //                   sizeof(float));
}
TEST_F(TestApiWhereUT, Where_half) {
  WhereTest<half>(ONE_BLK_SIZE / sizeof(half));
  WhereTest<half>(ONE_REPEAT_BYTE_SIZE / sizeof(half));
  WhereTest<half>((ONE_BLK_SIZE - sizeof(half)) / sizeof(half));
  WhereTest<half>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(half));
  // todo 因输入多，总buffer不够，导致用例无法执行
  //   WhereTest<half>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(half));
  //   WhereTest<half>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(half));
  //   WhereTest<half>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
  //                    (ONE_BLK_SIZE - sizeof(half))) /
  //                       sizeof(half));
}
TEST_F(TestApiWhereUT, Where_int64) {
  WhereTest<int64_t>(ONE_BLK_SIZE / sizeof(int64_t));
  WhereTest<int64_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int64_t));
  WhereTest<int64_t>((ONE_BLK_SIZE - sizeof(int64_t)) / sizeof(int64_t));
  WhereTest<int64_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int64_t));
  // todo 因输入多，总buffer不够，导致用例无法执行
  //   WhereTest<int64_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t));
  //   WhereTest<int64_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t));
  //   WhereTest<int64_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
  //                       (ONE_BLK_SIZE - sizeof(int64_t))) /
  //                          sizeof(int64_t));
}
TEST_F(TestApiWhereUT, Where_int32) {
  WhereTest<int32_t>(ONE_BLK_SIZE / sizeof(int32_t));
  WhereTest<int32_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int32_t));
  WhereTest<int32_t>((ONE_BLK_SIZE - sizeof(int32_t)) / sizeof(int32_t));
  WhereTest<int32_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int32_t));
  // todo 因输入多，总buffer不够，导致用例无法执行
  //   WhereTest<int32_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t));
  //   WhereTest<int32_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int32_t));
  //   WhereTest<int32_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
  //                       (ONE_BLK_SIZE - sizeof(int32_t))) /
  //                          sizeof(int32_t));
}
TEST_F(TestApiWhereUT, Where_int16) {
  WhereTest<int16_t>(ONE_BLK_SIZE / sizeof(int16_t));
  WhereTest<int16_t>(ONE_REPEAT_BYTE_SIZE / sizeof(int16_t));
  WhereTest<int16_t>((ONE_BLK_SIZE - sizeof(int16_t)) / sizeof(int16_t));
  WhereTest<int16_t>((ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(int16_t));
  // todo 因输入多，总buffer不够，导致用例无法执行
  //   WhereTest<int16_t>(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t));
  //   WhereTest<int16_t>((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(int16_t));
  //   WhereTest<int16_t>(((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
  //                       (ONE_BLK_SIZE - sizeof(int16_t))) /
  //                          sizeof(int16_t));
}
}  // namespace ge
