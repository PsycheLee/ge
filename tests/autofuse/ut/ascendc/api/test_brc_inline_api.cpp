#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
using namespace AscendC;

#include "utils.h"
#include "brc_inline_api.h"

enum class BinaryOp{
    Add,
    Sub,
    Div,
    Mul
};

template<class T>
void UbToGm(T* gm, LocalTensor<T>& local, uint64_t size) {
  for (int i = 0; i < size; i++) {
    gm[i] = local.GetValue(i);
  }
}

template<class T>
void GmToUb(LocalTensor<T>& local, T* gm, int size) {
  for (int i = 0; i < size; i++) {
    local.SetValue(i, gm[i]);
  }
}

template<class T>
void TestBrcInlineTwoDimApi(std::vector<int64_t>& input1_shape, std::vector<int64_t>& input2_shape, 
                               std::vector<int64_t>& output_shape, const uint8_t is_input0_block_brc,
                               const uint8_t is_input1_block_brc, BinaryOp op, void (*FUNC1)(const LocalTensor<T>&, 
                               const LocalTensor<T>&, const LocalTensor<T>&, const int32_t&),
                               void (*FUNC2)(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&,
                               uint64_t, const uint8_t, const BinaryRepeatParams&)) {
  int input1_size = 1;
  for (auto& shape:input1_shape) {
    input1_size *= shape;
  }
  int input2_size = 1;
  for (auto& shape:input2_shape) {
    input2_size *= shape;
  }
  int output_size = 1;
  for (auto& shape:output_shape) {
    output_size *= shape;
  }

  T *x1 = (T*)AscendC::GmAlloc(sizeof(T) * input1_size);
  T *x2 = (T*)AscendC::GmAlloc(sizeof(T) * input2_size);
  T *y = (T*)AscendC::GmAlloc(sizeof(T) * output_size);
  T *expect = (T*)AscendC::GmAlloc(sizeof(T) * output_size);

  for (int i = 0; i < input1_size; ++i) {
    x1[i] = (T)4;
  }

  for (int i = 0; i < input2_size; ++i) {
    x2[i] = (T)2;
  }

  switch (op) {
    case BinaryOp::Add:
      for (int i = 0; i < output_size; ++i) {
        expect[i] = (T)6;
      }
      break;
    case BinaryOp::Sub:
      for (int i = 0; i < output_size; ++i) {
        expect[i] = (T)2;
      }
      break;
    case BinaryOp::Mul:
      for (int i = 0; i < output_size; ++i) {
        expect[i] = (T)8;
      }
      break;
    case BinaryOp::Div:
      for (int i = 0; i < output_size; ++i) {
        expect[i] = (T)2;
      }
      break;
  }

  // 构造Api调用函数
  auto kernel = [](const std::vector<int64_t>& shape, const uint8_t is_input0_block_brc, const uint8_t is_input1_block_brc,
                   const int64_t first_axis_v_stride, const int64_t dtype_size, void (*FUNC1)(const LocalTensor<T>&, 
                   const LocalTensor<T>&, const LocalTensor<T>&, const int32_t&),
                   void (*FUNC2)(const LocalTensor<T>&, const LocalTensor<T>&, const LocalTensor<T>&,
                   uint64_t, const uint8_t, const BinaryRepeatParams&), T* x1, T* x2, T* y) {
    TPipe pipe;
    TBuf<TPosition::VECIN> x1Tensor, x2Tensor, outTensor, tmpTensor;
    int shape_size = 1;
    for (auto& size:shape) {
        shape_size *= size;
    }
    int64_t tmpSize = shape_size * sizeof(T);
    pipe.InitBuffer(x1Tensor, tmpSize);
    pipe.InitBuffer(x2Tensor, tmpSize);
    pipe.InitBuffer(tmpTensor, tmpSize);
    pipe.InitBuffer(outTensor, tmpSize);
    LocalTensor<uint8_t> tmp_buf = tmpTensor.Get<uint8_t>();
    LocalTensor<T> input1 = x1Tensor.Get<T>();
    LocalTensor<T> input2 = x2Tensor.Get<T>();
    LocalTensor<T> output = outTensor.Get<T>();

    if (is_input0_block_brc && !is_input1_block_brc) {
      GmToUb(input1, x1, shape_size);
      GmToUb(input2, x2, first_axis_v_stride);
    } else{
      GmToUb(input1, x1, first_axis_v_stride);
      GmToUb(input2, x2, shape_size);
    }

    BinaryBrcInlineApiWithTwoVectorizedAxis<T>(output, input1, input2, shape, is_input0_block_brc, 
                                               is_input1_block_brc, first_axis_v_stride, dtype_size,
                                               FUNC1, FUNC2);
    UbToGm(y, output, shape_size);
  };

  //调用kernel
  AscendC::SetKernelMode(KernelMode::AIV_MODE);

  ICPU_RUN_KF(kernel, 1, output_shape, is_input0_block_brc, is_input1_block_brc, output_shape[1], 
              sizeof(T), FUNC1, FUNC2, x1, x2, y);

  //验证结果
  int diff_count = 0;
  for (int i = 0; i < input2_size / 2; ++i) {
    auto diff = (double)(y[i] - expect[i]);
    if (diff < -1e-5 || diff > 1e-5) {
        diff_count++;
    }
  }
  EXPECT_EQ(diff_count, 0);
}

TEST(TestApiBroInline, Test_Add_Float_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Add;

  using AddNormalPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Add;
  BinaryOp op = BinaryOp::Add;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<float>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Add_Half_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Add;

  using AddNormalPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Add;
  BinaryOp op = BinaryOp::Add;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<half>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Add_Int32_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Add;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Add;
  BinaryOp op = BinaryOp::Add;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int32_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Add_Int16_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Add;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Add;
  BinaryOp op = BinaryOp::Add;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int16_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Sub_Float_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Sub;

  using AddNormalPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Sub;
  BinaryOp op = BinaryOp::Sub;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<float>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Sub_Half_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Sub;

  using AddNormalPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Sub;
  BinaryOp op = BinaryOp::Sub;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<half>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Sub_Int32_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Sub;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Sub;
  BinaryOp op = BinaryOp::Sub;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int32_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Sub_Int16_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Sub;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Sub;
  BinaryOp op = BinaryOp::Sub;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int16_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Mul_Float_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Mul;

  using AddNormalPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Mul;
  BinaryOp op = BinaryOp::Mul;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<float>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Mul_Half_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Mul;

  using AddNormalPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Mul;
  BinaryOp op = BinaryOp::Mul;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<half>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Mul_Int32_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Mul;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, const LocalTensor<int32_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Mul;
  BinaryOp op = BinaryOp::Mul;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int32_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Mul_Int16_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Mul;

  using AddNormalPtr = 
    void (*)(const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, const LocalTensor<int16_t>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Mul;
  BinaryOp op = BinaryOp::Mul;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<int16_t>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Div_Float_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Div;

  using AddNormalPtr = 
    void (*)(const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Div;
  BinaryOp op = BinaryOp::Div;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<float>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}

TEST(TestApiBroInline, Test_Div_Half_Two_Axis) {
  using AddCounterPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, const int32_t&);
  AddCounterPtr cPtr = &AscendC::Div;

  using AddNormalPtr = 
    void (*)(const LocalTensor<half>&, const LocalTensor<half>&, const LocalTensor<half>&, uint64_t, 
    const uint8_t, const BinaryRepeatParams&);
  AddNormalPtr nPtr = &AscendC::Div;
  BinaryOp op = BinaryOp::Div;
  std::vector<std::vector<int64_t>> input1_shape = {{58,192},{2,192},{40,200},{2,200},{192},{192},{200},{200}};
  std::vector<std::vector<int64_t>> input2_shape = {{192},{192},{200},{200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<std::vector<int64_t>> output_shape = {{58,192},{2,192},{40,200},{2,200},{58,192},{2,192},{40,200},{2,200}};
  std::vector<uint8_t> is_input1_block_brc = {1,1,1,1,0,0,0,0};
  std::vector<uint8_t> is_input2_block_brc = {0,0,0,0,1,1,1,1};
  for (auto idx = 0; idx < input1_shape.size(); idx++) {
    TestBrcInlineTwoDimApi<half>(input1_shape[idx], input2_shape[idx], output_shape[idx], is_input1_block_brc[idx],
                                    is_input2_block_brc[idx], op, cPtr, nPtr);
  }
}