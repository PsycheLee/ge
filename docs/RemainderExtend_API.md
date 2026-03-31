# RemainderExtend 自动融合接口

## 功能说明

RemainderExtend 接口用于计算余数运算，实现数学公式：

```
dst = dividend - floor(dividend / divisor) * divisor
```

该接口将除法、向下取整、乘法、减法四个操作融合为一个算子，减少中间结果的存储和搬运，提升计算效率。

**计算步骤**：
1. `div_res = dividend / divisor` - 除法运算
2. `floor_res = Cast(div_res, CAST_FLOOR)` - 向下取整
3. `mul_res = floor_res * divisor` - 乘法运算
4. `dst = dividend - mul_res` - 减法运算得到余数

**支持的数据类型**：
- `float`：输入 float，输出 float
- `int32`：输入 int32，输出 float（内部转为 float 计算）

---

## 函数原型

```cpp
template <typename T, bool isReuseSource = false>
__aicore__ inline void RemainderExtend(
    const LocalTensor<typename std::conditional<AscendC::IsSameType<T, int32_t>::value, float, T>::type> &dst,
    const LocalTensor<T> &dividend,
    const LocalTensor<T> &divisor,
    const LocalTensor<uint8_t> &tmp_buf,
    const uint32_t calCount
);
```

---

## 参数说明

| 参数名 | 类型 | 说明 |
|--------|------|------|
| `dst` | `LocalTensor<float>` (int32输入) 或 `LocalTensor<float>` (float输入) | 输出张量，存储余数计算结果。float 输入时为 float 类型，int32 输入时为 float 类型 |
| `dividend` | `LocalTensor<T>` | 被除数张量，支持 float 或 int32 类型 |
| `divisor` | `LocalTensor<T>` | 除数张量，支持 float 或 int32 类型，与 dividend 类型相同 |
| `tmp_buf` | `LocalTensor<uint8_t>` | 临时缓冲区，用于存储中间计算结果。大小需满足 `calCount * sizeof(float) * 3`，且至少 96 字节 |
| `calCount` | `uint32_t` | 需要计算的元素个数 |

**模板参数说明**：

| 参数 | 说明 |
|------|------|
| `T` | 输入数据类型，支持 `float` 或 `int32_t` |
| `isReuseSource` | 是否复用源张量（预留参数，当前未使用） |

**输出类型推导规则**：
- 当 `T = float` 时，输出类型为 `float`
- 当 `T = int32_t` 时，输出类型为 `float`

---

## 返回值说明

无返回值。计算结果直接写入 `dst` 张量。

---

## 约束说明

1. **数据类型约束**：
   - 仅支持 `float` 和 `int32_t` 输入类型
   - `int32_t` 输入时，输出为 `float` 类型

2. **临时缓冲区约束**：
   - 最小大小：`96` 字节（满足 3 个最小块大小 32 字节）
   - 推荐大小：`calCount * sizeof(float) * 3` 字节
   - 缓冲区用于存储 3 个中间结果：div_res、floor_res、mul_res

3. **数值约束**：
   - 大 int32 值（超出 \([-2^{24}, 2^{24}]\) 范围）转为 float 时可能有精度损失
   - 除零行为遵循 IEEE 754 标准：
     - `dividend > 0, divisor = 0`：结果为 `+inf`
     - `dividend < 0, divisor = 0`：结果为 `-inf`
     - `dividend = 0, divisor = 0`：结果为 `NaN`

4. **内存对齐约束**：
   - 临时缓冲区按 32 字节对齐处理
   - `DataCopy` 操作需要 32 字节对齐（int32 处理路径内部自动对齐）

---

## 调用示例

### 示例一：float 类型

**场景描述**：计算两个 float 张量的余数

**参数配置**：
- `calCount` = 256（计算 256 个元素）
- 输入类型：`float`
- 输出类型：`float`

**输入数据**：
```
dividend = [10.0, 15.0, 20.0, 25.0, 30.0, ...]  // 256 个 float
divisor  = [3.0,  4.0,  7.0,  6.0,  8.0,  ...]  // 256 个 float
```

**输出数据**：
```
dst = [1.0, 3.0, 6.0, 1.0, 6.0, ...]  // 256 个 float
```

**计算过程示例**：
```
元素 0: 10.0 - floor(10.0 / 3.0) * 3.0 = 10.0 - 3.0 * 3.0 = 1.0
元素 1: 15.0 - floor(15.0 / 4.0) * 4.0 = 15.0 - 3.0 * 4.0 = 3.0
元素 2: 20.0 - floor(20.0 / 7.0) * 7.0 = 20.0 - 2.0 * 7.0 = 6.0
元素 3: 25.0 - floor(25.0 / 6.0) * 6.0 = 25.0 - 4.0 * 6.0 = 1.0
元素 4: 30.0 - floor(30.0 / 8.0) * 8.0 = 30.0 - 3.0 * 8.0 = 6.0
```

**代码示例**：

```cpp
#include "remainder.h"

class KernelRemainderFloat {
public:
    __aicore__ inline void Init(GM_ADDR dividendGM, GM_ADDR divisorGM, GM_ADDR dstGM) {
        constexpr uint32_t calCount = 256;
        
        dividendGm.SetGlobalBuffer((__gm__ float *)dividendGM, calCount);
        divisorGm.SetGlobalBuffer((__gm__ float *)divisorGM, calCount);
        dstGm.SetGlobalBuffer((__gm__ float *)dstGM, calCount);
        
        // 初始化队列：输入、输出各 256 个 float，临时缓冲区 256 * 4 * 3 = 3072 字节
        pipe.InitBuffer(dividendQueue, 1, calCount * sizeof(float));
        pipe.InitBuffer(divisorQueue, 1, calCount * sizeof(float));
        pipe.InitBuffer(dstQueue, 1, calCount * sizeof(float));
        pipe.InitBuffer(tmpQueue, 1, calCount * sizeof(float) * 3);
    }

    __aicore__ inline void Process() {
        constexpr uint32_t calCount = 256;
        
        auto dividendLocal = dividendQueue.AllocTensor<float>();
        auto divisorLocal = divisorQueue.AllocTensor<float>();
        auto tmpLocal = tmpQueue.AllocTensor<uint8_t>();
        auto dstLocal = dstQueue.AllocTensor<float>();
        
        // 从 Global Memory 拷贝数据到 Local Memory
        AscendC::DataCopy(dividendLocal, dividendGm[0], calCount);
        AscendC::DataCopy(divisorLocal, divisorGm[0], calCount);
        
        // 调用 RemainderExtend 接口
        RemainderExtend<float>(dstLocal, dividendLocal, divisorLocal, tmpLocal, calCount);
        
        // 将结果拷贝回 Global Memory
        AscendC::DataCopy(dstGm[0], dstLocal, calCount);
        
        // 释放张量
        dividendQueue.FreeTensor(dividendLocal);
        divisorQueue.FreeTensor(divisorLocal);
        tmpQueue.FreeTensor(tmpLocal);
        dstQueue.FreeTensor(dstLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> dividendQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> divisorQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> dstQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> tmpQueue;
    AscendC::GlobalTensor<float> dividendGm;
    AscendC::GlobalTensor<float> divisorGm;
    AscendC::GlobalTensor<float> dstGm;
};

// 核函数入口
__global__ __vector__ void remainder_float_kernel(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR dst) {
    KernelRemainderFloat op;
    op.Init(dividend, divisor, dst);
    op.Process();
}
```

---

### 示例二：int32 类型

**场景描述**：计算两个 int32 张量的余数，输出为 float 类型

**参数配置**：
- `calCount` = 64（计算 64 个元素）
- 输入类型：`int32_t`
- 输出类型：`float`

**输入数据**：
```
dividend = [100, 150, 200, 250, 300, ...]  // 64 个 int32
divisor  = [7,  11, 13, 17, 19,  ...]      // 64 个 int32
```

**输出数据**：
```
dst = [2.0, 7.0, 5.0, 12.0, 15.0, ...]  // 64 个 float
```

**计算过程示例**：
```
元素 0: 100 - floor(100 / 7) * 7 = 100 - 14 * 7 = 2.0
元素 1: 150 - floor(150 / 11) * 11 = 150 - 13 * 11 = 7.0
元素 2: 200 - floor(200 / 13) * 13 = 200 - 15 * 13 = 5.0
元素 3: 250 - floor(250 / 17) * 17 = 250 - 14 * 17 = 12.0
元素 4: 300 - floor(300 / 19) * 19 = 300 - 15 * 19 = 15.0
```

**代码示例**：

```cpp
#include "remainder.h"

class KernelRemainderInt32 {
public:
    __aicore__ inline void Init(GM_ADDR dividendGM, GM_ADDR divisorGM, GM_ADDR dstGM) {
        constexpr uint32_t calCount = 64;
        
        dividendGm.SetGlobalBuffer((__gm__ int32_t *)dividendGM, calCount);
        divisorGm.SetGlobalBuffer((__gm__ int32_t *)divisorGM, calCount);
        dstGm.SetGlobalBuffer((__gm__ float *)dstGM, calCount);
        
        // 初始化队列
        // 输入：64 个 int32 = 256 字节
        // 输出：64 个 float = 256 字节
        // 临时缓冲区：最小 96 字节（满足 3 * 32 字节对齐要求）
        pipe.InitBuffer(dividendQueue, 1, calCount * sizeof(int32_t));
        pipe.InitBuffer(divisorQueue, 1, calCount * sizeof(int32_t));
        pipe.InitBuffer(dstQueue, 1, calCount * sizeof(float));
        pipe.InitBuffer(tmpQueue, 1, 96);  // 最小临时缓冲区
    }

    __aicore__ inline void Process() {
        constexpr uint32_t calCount = 64;
        
        auto dividendLocal = dividendQueue.AllocTensor<int32_t>();
        auto divisorLocal = divisorQueue.AllocTensor<int32_t>();
        auto tmpLocal = tmpQueue.AllocTensor<uint8_t>();
        auto dstLocal = dstQueue.AllocTensor<float>();
        
        // 从 Global Memory 拷贝数据到 Local Memory
        AscendC::DataCopy(dividendLocal, dividendGm[0], calCount);
        AscendC::DataCopy(divisorLocal, divisorGm[0], calCount);
        
        // 调用 RemainderExtend 接口（int32 输入，float 输出）
        RemainderExtend<int32_t>(dstLocal, dividendLocal, divisorLocal, tmpLocal, calCount);
        
        // 将结果拷贝回 Global Memory
        AscendC::DataCopy(dstGm[0], dstLocal, calCount);
        
        // 释放张量
        dividendQueue.FreeTensor(dividendLocal);
        divisorQueue.FreeTensor(divisorLocal);
        tmpQueue.FreeTensor(tmpLocal);
        dstQueue.FreeTensor(dstLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> dividendQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> divisorQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> dstQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> tmpQueue;
    AscendC::GlobalTensor<int32_t> dividendGm;
    AscendC::GlobalTensor<int32_t> divisorGm;
    AscendC::GlobalTensor<float> dstGm;
};

// 核函数入口
__global__ __vector__ void remainder_int32_kernel(
    GM_ADDR dividend, GM_ADDR divisor, GM_ADDR dst) {
    KernelRemainderInt32 op;
    op.Init(dividend, divisor, dst);
    op.Process();
}
```

---

## 临时缓冲区大小计算

临时缓冲区大小可通过以下公式计算：

```cpp
// 推荐：根据 calCount 计算
size_t tmpBufSize = calCount * sizeof(float) * 3;

// 最小值：96 字节（满足硬件对齐要求）
size_t minTmpBufSize = 96;

// 实际使用时取较大值
size_t actualTmpBufSize = std::max(tmpBufSize, minTmpBufSize);
```

或使用 `CalcRemainderTmpSize` 函数计算：

```cpp
#include "ascir_utils.h"

// 在 AscIR 图优化阶段计算临时缓冲区大小
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcRemainderTmpSize(const ge::AscNode &node);
```

---

## 相关接口

| 接口 | 说明 |
|------|------|
| `CalcRemainderTmpSize` | 计算临时缓冲区大小（AscIR 阶段使用） |
| `GetRemainderTmpBufferFactorSize` | 获取临时缓冲区因子大小 |

---

## 版本支持

- CANN 版本：9.0.0 及以上
- 芯片架构：Ascend C 系列芯片
