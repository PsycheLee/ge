// Ascend C 向量加法算子实现（替代原Triton算子）
#include "acl/acl.h"
#include "aicpu/aicpu_kernel.h"
#include "aicpu/common/aicpu_utils.h"
#include "ascendc/ascendc_runtime.h"
#include "ascendc/ascendc_op_api.h"

// ===================== 1. 核函数实现（对应Triton的add_kernel） =====================
// 核函数运行在AI Core上，实现分块向量加法
// blockDim: 每个block的线程数（对应Triton的BLOCK_SIZE）
// blockId: 对应Triton的pid（每个block处理一个数据块）
__aicore__ void AddKernel(
    const float* x_ptr,       // 输入x指针
const float* y_ptr,       // 输入y指针
float* output_ptr,        // 输出指针
int64_t n_elements,       // 向量总长度
int64_t block_size        // 分块大小（对应Triton的BLOCK_SIZE）
) {
  // 1. 获取当前block的ID（对应Triton的pid）
int64_t block_id = get_block_id(0);  // 一维block网格，取第0维ID
                                                      // 2. 计算当前block的起始位置
int64_t block_start = block_id * block_size;
// 3. 遍历当前block内的元素（对应Triton的tl.arange(0, BLOCK_SIZE)）
for (int64_t idx_in_block = 0; idx_in_block < block_size; idx_in_block++) {
    int64_t global_idx = block_start + idx_in_block;
// 4. 越界掩码（对应Triton的mask = offsets < n_elements）
if (global_idx >= n_elements) {
continue;
}
// 5. 核心计算：x + y（对应Triton的output = x + y）
output_ptr[global_idx] = x_ptr[global_idx] + y_ptr[global_idx];
}
}

// ===================== 2. 算子封装（注册为Ascend C算子） =====================
// 算子参数定义
struct AddOpParams {
    const float* x;
const float* y;
float* output;
int64_t n_elements;
int64_t block_size = 1024;  // 对应原Triton的BLOCK_SIZE_VALUE
};

// 算子执行入口
ascendc::Status AddOpExecute(const AddOpParams& params) {
                                                        // 校验输入有效性
if (params.x == nullptr || params.y == nullptr || params.output == nullptr) {
    ASCENDC_LOGE("AddOp input/output pointer is null");
return ascendc::STATUS_ERROR;
}
if (params.n_elements <= 0) {
ASCENDC_LOGE("AddOp n_elements must be positive, got %ld", params.n_elements);
return ascendc::STATUS_ERROR;
}

// 计算需要的总block数（向上取整）
int64_t total_blocks = (params.n_elements + params.block_size - 1) / params.block_size;
// 配置核函数启动参数：一维block网格，每个block处理一个数据块
ascendc::KernelLaunchConfig config;
config.blockDim = ascendc::Dim3(params.block_size, 1, 1);  // 每个block的线程数
config.gridDim = ascendc::Dim3(total_blocks, 1, 1);       // block总数

                                                             // 启动核函数（对应Triton的kernel launch）
ASCENDC_CHECK_KERNEL_LAUNCH(
AddKernel,                  // 核函数
config,                     // 启动配置
params.x,                   // 输入x
params.y,                   // 输入y
params.output,              // 输出
params.n_elements,          // 向量长度
params.block_size           // 分块大小
);

return ascendc::STATUS_SUCCESS;
}

// ===================== 3. 算子注册（适配昇腾框架调用） =====================
// 算子信息定义
ASCENDC_REGISTER_OP("AddOp") \
.Input("x", "float", "input tensor x") \
.Input("y", "float", "input tensor y") \
.Output("output", "float", "output tensor") \
.Attr("block_size", "int64_t", "block size for tiling", 1024) \
.KernelFunc(AddOpExecute);

// ===================== 4. 编译与调用示例 =====================
#ifdef ASCENDC_COMPILE_TEST
int main() {
// 初始化Ascend C运行时
ascendc::Runtime::Init();

// 模拟输入数据
const int64_t n = 10000;  // 向量长度（非1024整数倍，测试越界逻辑）
float* x = new float[n];
float* y = new float[n];
float* output = new float[n];

// 初始化输入数据
for (int64_t i = 0; i < n; i++) {
    x[i] = static_cast<float>(i);
y[i] = static_cast<float>(i * 2);
}

// 构造算子参数
AddOpParams params{
.x = x,
.y = y,
.output = output,
.n_elements = n,
.block_size = 1024
};

// 执行算子
auto status = AddOpExecute(params);
if (status != ascendc::STATUS_SUCCESS) {
ASCENDC_LOGE("AddOp execute failed");
return -1;
}

// 验证结果（前10个元素）
for (int64_t i = 0; i < 10; i++) {
    ASCENDC_LOGI("output[%ld] = %f (expected: %f)", i, output[i], x[i] + y[i]);
}

// 释放资源
delete[] x;
delete[] y;
delete[] output;
ascendc::Runtime::Destroy();

return 0;
}
#endif
