

# 问题
## 存在shape中带有-1/-2的算子

## 模型存在对 Tiling 值有依赖的算子，但是未配置 Tiling 下沉



## unknown shape 与 fixed feature memory

unknown shape 不能用 fixed feature memory，原因是：
1. 内存大小不确定
2. 地址无法固定
3. 复用困难
4. 性能考虑


## HostCpu Engine 被标识为 unknown shape 的原因

- HostCpu Engine 依赖运行时调度器来执行
- 它的执行需要在运行时动态调度，不能在编译器期完全确定
- 因此被标记为 unknown shape，需要运行时动态调度



InferShapeForPreprocess 

GEPass::Run

InferAndUpdate
