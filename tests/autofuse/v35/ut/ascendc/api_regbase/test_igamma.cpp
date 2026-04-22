#include <cmath>
#include <random>
#include <algorithm>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"

using namespace AscendC;


/*
template <typename T>
struct BinaryInputParam {
  T *y{};
  T *x1{};
  T *x2{};
  T *exp{};
  uint32_t size{};
};
*/


class TestApiIgamma :public testing::Test {
    protected:
    template <typename T>
    static void InvokeIgammaKernel(BinaryInputParam<T> &param) {
        TPipe tpipe;
        TBuf<TPosition::VECCALC> aBuf, xBuf, dstBuf;
        tpipe.InitBuffer(aBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(xBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(dstBuf, sizeof(T) * param.size);
        LocalTensor<T> aTensor = aBuf.Get<T>();
        LocalTensor<T> xTensor = xBuf.Get<T>();
        LocalTensor<T> dstTensor = dstBuf.Get<T>();

        GmToUb(aTensor, param.x1, param.size);
        GmToUb(xTensor, param.x2, param.size);
        // AscendC::Igamma<T>(dstTensor, aTensor, xTensor, param.size);
        UbToGm(param.y, dstTensor, param.size);
    }

    template <typename T>
    static void InvokeIgammacKernel(BinaryInputParam<T> &param) {
        TPipe tpipe;
        TBuf<TPosition::VECCALC> aBuf, xBuf, dstBuf;
        tpipe.InitBuffer(aBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(xBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(dstBuf, sizeof(T) * param.size);
        LocalTensor<T> aTensor = aBuf.Get<T>();
        LocalTensor<T> xTensor = xBuf.Get<T>();
        LocalTensor<T> dstTensor = dstBuf.Get<T>();

        GmToUb(aTensor, param.x1, param.size);
        GmToUb(xTensor, param.x2, param.size);
        // AscendC::Igamma<T>(dstTensor, aTensor, xTensor, param.size);
        UbToGm(param.y, dstTensor, param.size);
    }

    template <typename T>
    static void CreateTensorInput_Igammac_Branch1(BinaryInputParam<T> &param) {
        param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.x1 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.x2 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

        std::mt19937 eng(1);
        std::uniform_real_distribution<float> distA(20.1f, 199.9f);   // a 的范围: 20.1 ~ 199.9
        std::uniform_real_distribution<float> distRelDev(0.0f, 0.299f); // 相对偏差: 0 ~ 0.299
        std::uniform_int_distribution<int> distSign(0, 1);             // 用于选择符号

        for (int i = 0; i < param.size; i++) {
            T a = static_cast<T>(distA(eng));
            T relDev = static_cast<T>(distRelDev(eng));
            int sign = distSign(eng);  // sign = 0 或 1
            T x = a * (1 + ((sign == 0) ? -relDev : relDev));

            param.x1[i] = a;
            param.x2[i] = x;
            param.exp[i] = calc_igammac_float_cpu(a, x);  // 需要 boost/math/special_functions/gamma.hpp
        }
    }

    template <typename T>
    static void CreateTensorInput_Igammac_Branch2(BinaryInputParam<T> &param) {
        param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.x1 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.x2 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

        std::mt19937 eng(1);
        std::uniform_real_distribution<float> distA(200.1f, 10000.0f);
        std::uniform_real_distribution<float> distRatio(-0.999f, 0.999f);  // 比例范围: -0.999 ~ 0.999

        for (int i = 0; i < param.size; i++) {
            T a = static_cast<T>(distA(eng));
            T maxDev = static_cast<T>(4.5 / sqrt(static_cast<double>(a)));  // 4.5 / sqrt(a)
            T ratio = static_cast<T>(distRatio(eng));                        // -0.999 ~ 0.999
            T x = a * (1 + ratio * maxDev);

            param.x1[i] = a;
            param.x2[i] = x;
            param.exp[i] = calc_igammac_float_cpu(a, x);
        }
    }

    // template <typename T>
    // static uint32_t Valid(T *y, T *exp, size_t comp_size) {
    //     uint32_t diff_count = 0;
    //     for (uint32_t i = 0; i < comp_size; i++) {
    //         if (y[i] != exp[i]) {
    //             diff_count++;
    //         }
    //     }
    //     return diff_count;
    // }

    template <typename T>
    static void IgammacTest(const int32_t size) {
        BinaryInputParam<T> param{};
        param.size = size;
        CreateTensorInput_Igammac_Branch1(param);

        // // 构造Api调用函数
        // auto kernel = [&param] { InvokeKernel(param); };

        // // 调用kernel
        // AscendC::SetKernelMode(KernelMode::AIV_MODE);
        // ICPU_RUN_KF(kernel, 1);

        // // 验证结果
        // uint32_t diff_count = Valid<T>(param.y, param.exp, param.size);
        // EXPECT_EQ(diff_count, 0);
    }
};

TEST_F(TestApiIgamma, igammac_branch_1) {
    IgammacTest<float>(64);
}