#include <cmath>
#include <random>
#include <algorithm>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/erfinv.h"

using namespace AscendC;

namespace ge {

template <typename T>
struct TensorInputParam {
    T *dst{};
    T *exp{};
    T *src{};
    int32_t size{0};
};

class TestApiErfinv :public testing::Test {
protected:
    template <typename T>
    static void InvokeTensorKernel(TensorInputParam<T> &param) {
        TPipe tpipe;
        TBuf<TPosition::VECCALC> srcBuf, dstBuf;
        tpipe.InitBuffer(srcBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(dstBuf, sizeof(T) * param.size);

        LocalTensor<T> l_src = srcBuf.Get<T>();
        LocalTensor<T> l_dst = dstBuf.Get<T>();

        GmToUb(l_src, param.src0, param.size);
        AscendC::Erfinv<T>(l_dst, l_src, param.size);
        UbToGm(param.dst, l_dst, param.size);
    }

    template <typename T>
    static void CreateTensorInput(TensorInputParam<T> &param) {
        // 构造测试输入和预期结果
        param.dst = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.src = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

        std::mt19937 eng(1);

        auto distr = []() {
            if constexpr (std::is_integral_v<T>) {
                return std::uniform_int_distribution<int32_t>(-1, 1);
            } else {
                return std::uniform_real_distribution<float>(-1.0f, 1.0f);
            }
        }();
        // std::uniform_int_distribution distr(0, input_range);  // Define the range
        // std::uniform_real_distribution<float> distr(-10.0f, static_cast<float>(input_range));

        for (int i = 0; i < param.size; i++) {
            T input = static_cast<T>(distr(eng));
            param.src[i] = input;
            param.exp[i] = 0;
        }
    }

    template <typename T>
    static uint32_t Valid(T *dst, T *exp, size_t comp_size) {
        uint32_t diff_count = 0;
        for (uint32_t i = 0; i < comp_size; i++) {
            if (dst[i] != exp[i]) {
                diff_count++;
            }
        }
        return diff_count;
    }

    template <typename T>
    static void MainTest(const int32_t size) {
        TensorInputParam<T> param{};
        param.size = size;
        CreateTensorInput(param);

        // 构造Api调用函数
        auto kernel = [&param] { InvokeTensorKernel(param); };

        // 调用kernel
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(kernel, 1);

        // 验证结果
        uint32_t diff_count = Valid<T>(param.dst, param.exp, param.size);
        EXPECT_EQ(diff_count, 0);
    }
};

TEST_F(TestApiErfinv, Erfinv_Float_Success) {
    MainTest<float>(10);
}

TEST_F(TestApiErfinv, Erfinv_Half_Success) {
    MainTest<half>(10);
}

}  // namespace ge