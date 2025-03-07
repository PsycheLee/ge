#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "load_concat_store_tiling_data.h"
extern "C" __global__ __aicore__ void load_concat_store(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, load_concat_storeTilingData tiling);
extern "C" void GetTiling(load_concat_storeTilingData& tiling_data);
extern "C" __global__ __aicore__ void load_concat_store_kernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling){
    load_concat_store(x1, x2, y, workspace, *(load_concat_storeTilingData*)tiling);
}

TEST(E2E_LoadConcatStore_Code, CalculateCorrect_Concat)
{
    uint32_t block_dim = 1;
    int test_shape_x1[2] = {31, 17};
    int test_shape_x2[2] = {31, 6};
    int test_size_x1 = test_shape_x1[0] * test_shape_x1[1];
    int test_size_x2 = test_shape_x2[0] * test_shape_x2[1];
    int test_size_y = test_shape_x1[0] * (test_shape_x1[1] + test_shape_x2[1]);

    load_concat_storeTilingData tiling_data;
    float* x1 = (float*)AscendC::GmAlloc(test_size_x1 * sizeof(float));
    float* x2 = (float*)AscendC::GmAlloc(test_size_x2 * sizeof(float));
    float* y = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));
    float* expect = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));

    // Prepare test and expect data
    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1]; j++){
          x1[i * test_shape_x1[1] + j] = j;
        }
    }
    for (int i = 0; i < test_shape_x2[0]; i++) {
        for (int j = 0; j < test_shape_x2[1]; j++){
          x2[i * test_shape_x2[1] + j] = j + test_shape_x1[1];
        }
    }

    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1] + test_shape_x2[1]; j++){
          expect[i *(test_shape_x1[1] + test_shape_x2[1]) + j] = j;
        }
    }

    // Launch
    tiling_data.block_dim = block_dim;
    tiling_data.s0 = test_shape_x1[0];
    tiling_data.s1 = test_shape_x1[1];
    tiling_data.s2 = test_shape_x2[1];
    tiling_data.tiling_key = 0;
    GetTiling(tiling_data);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(load_concat_store_kernel, tiling_data.block_dim, (uint8_t*)x1, (uint8_t*)x2, (uint8_t*)y, nullptr, (uint8_t*)&tiling_data);

    // Count difference
    uint32_t diff_count = 0;
    for (int i = 0; i < test_size_y; i++) {
        half diff = y[i] - expect[i];
        if ((i % 8 == 0) && (i != 0)) {
        }
        if (diff > (half)0.0001 || diff < (half)-0.0001) {
            diff_count++;
        }
    }

    EXPECT_EQ(diff_count, 0) << " of " << test_size_y;

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(expect);
}

#include "load_concat_store_intermediate_axis_tiling_data.h"
extern "C" void CodegenTiling_InterAxis(load_concat_store_intermediate_axisTilingData& tiling_data);
extern "C" __global__ __aicore__ void load_concat_store_intermediate_axis(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, load_concat_store_intermediate_axisTilingData tiling);
extern "C" __global__ __aicore__ void load_concat_store_inter_axis_kernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling){
    load_concat_store_intermediate_axis(x1, x2, y, workspace, *(load_concat_store_intermediate_axisTilingData*)tiling);
}

TEST(E2E_LoadConcatStore_Code, CalculateCorrect_ConcatInterAxis)
{
    uint32_t block_dim = 48;
    int test_shape_x1[3] = {1584, 4, 3};
    int test_shape_x2[3] = {1584, 4, 3};
    int test_size_x1 = test_shape_x1[0] * test_shape_x1[1] * test_shape_x1[2];
    int test_size_x2 = test_shape_x2[0] * test_shape_x2[1] * test_shape_x2[2];
    int test_size_y = test_shape_x1[0] * (test_shape_x1[1] + test_shape_x2[1]) * test_shape_x1[2];

    load_concat_store_intermediate_axisTilingData tiling_data;
    float* x1 = (float*)AscendC::GmAlloc(test_size_x1 * sizeof(float));
    float* x2 = (float*)AscendC::GmAlloc(test_size_x2 * sizeof(float));
    float* y = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));
    float* expect = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));

    // Prepare test and expect data
    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1]; j++){
            for (int k = 0; k < test_shape_x1[2]; k++) {
              x1[i * test_shape_x1[1] * test_shape_x1[2] + j * test_shape_x1[2] + k] =  k;
            }
        }
    }
    for (int i = 0; i < test_shape_x2[0]; i++) {
        for (int j = 0; j < test_shape_x2[1]; j++){
          for (int k = 0; k < test_shape_x2[2]; k++){
            x2[i * test_shape_x2[1] * test_shape_x2[2] + j * test_shape_x2[2] + k] =  k;
          }
        }
    }

    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1] + test_shape_x2[1]; j++){
          for (int k = 0; k < test_shape_x1[2]; k++) {
            expect[i *(test_shape_x1[1] + test_shape_x2[1]) * test_shape_x1[2] + j * test_shape_x1[2] + k] = k;
          }
        }
    }

    // Launch
    tiling_data.block_dim = block_dim;
    tiling_data.s0 = test_shape_x1[0];
    tiling_data.s1 = test_shape_x1[1];
    tiling_data.s2 = test_shape_x2[1];
    tiling_data.s3 = test_shape_x2[2];
    tiling_data.tiling_key = 0;
    CodegenTiling_InterAxis(tiling_data);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(load_concat_store_inter_axis_kernel, tiling_data.block_dim, (uint8_t*)x1, (uint8_t*)x2, (uint8_t*)y, nullptr, (uint8_t*)&tiling_data);

    // Count difference
    uint32_t diff_count = 0;
    for (int i = 0; i < test_size_y; i++) {
        half diff = y[i] - expect[i];
        if ((i % 8 == 0) && (i != 0)) {
        }
        if (diff > (half)0.0001 || diff < (half)-0.0001) {
            diff_count++;
        }
    }

    EXPECT_EQ(diff_count, 0) << " of " << test_size_y;

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(expect);
}

#include "load_concat_store_3d_last_axis_tiling_data.h"
extern "C" void CodegenTiling_3d_last_axis(load_concat_store_3d_last_axisTilingData& tiling_data);
extern "C" __global__ __aicore__ void load_concat_store_3d_last_axis(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, load_concat_store_3d_last_axisTilingData tiling);
extern "C" __global__ __aicore__ void load_concat_store_3d_last_axis_kernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling){
    load_concat_store_3d_last_axis(x1, x2, y, workspace, *(load_concat_store_3d_last_axisTilingData*)tiling);
}

TEST(E2E_LoadConcatStore_Code, CalculateCorrect_3dLastAxis)
{
    uint32_t block_dim = 1;
    int test_shape_x1[3] = {3, 4, 3};
    int test_shape_x2[3] = {3, 4, 3};
    int test_size_x1 = test_shape_x1[0] * test_shape_x1[1] * test_shape_x1[2];
    int test_size_x2 = test_shape_x2[0] * test_shape_x2[1] * test_shape_x2[2];
    int test_size_y = test_shape_x1[0] *  test_shape_x1[1] * (test_shape_x1[2] + test_shape_x2[2]);

    load_concat_store_3d_last_axisTilingData tiling_data;
    float* x1 = (float*)AscendC::GmAlloc(test_size_x1 * sizeof(float));
    float* x2 = (float*)AscendC::GmAlloc(test_size_x2 * sizeof(float));
    float* y = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));
    float* expect = (float*)AscendC::GmAlloc(test_size_y * sizeof(float));

    // Prepare test and expect data
    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1]; j++){
            for (int k = 0; k < test_shape_x1[2]; k++) {
              x1[i * test_shape_x1[1] * test_shape_x1[2] + j * test_shape_x1[2] + k] =  k;
            }
        }
    }
    for (int i = 0; i < test_shape_x2[0]; i++) {
        for (int j = 0; j < test_shape_x2[1]; j++){
          for (int k = 0; k < test_shape_x2[2]; k++){
            x2[i * test_shape_x2[1] * test_shape_x2[2] + j * test_shape_x2[2] + k] =  k + test_shape_x1[2];
          }
        }
    }

    for (int i = 0; i < test_shape_x1[0]; i++) {
        for (int j = 0; j < test_shape_x1[1]; j++){
          for (int k = 0; k < test_shape_x1[2] + test_shape_x2[2]; k++) {
            expect[i *(test_shape_x1[1]) * (test_shape_x1[2] + test_shape_x2[2]) + j * (test_shape_x1[2] + test_shape_x2[2]) + k] = k;
          }
        }
    }

    // Launch
    tiling_data.block_dim = block_dim;
    tiling_data.s0 = test_shape_x1[0];
    tiling_data.s1 = test_shape_x1[1];
    tiling_data.s2 = test_shape_x1[2];
    tiling_data.s3 = test_shape_x2[2];
    tiling_data.tiling_key = 0;
    CodegenTiling_3d_last_axis(tiling_data);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(load_concat_store_3d_last_axis_kernel, tiling_data.block_dim, (uint8_t*)x1, (uint8_t*)x2, (uint8_t*)y, nullptr, (uint8_t*)&tiling_data);

    // Count difference
    uint32_t diff_count = 0;
    for (int i = 0; i < test_size_y; i++) {
        half diff = y[i] - expect[i];
        if ((i % 8 == 0) && (i != 0)) {
        }
        if (diff > (half)0.0001 || diff < (half)-0.0001) {
            diff_count++;
        }
    }

    EXPECT_EQ(diff_count, 0) << " of " << test_size_y;

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(expect);
}
