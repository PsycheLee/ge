## 背景
1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**
通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

commit 47b1ce384fef73671c982e2d1c945ab06729f7fb和commit e9e7cb9ed69b20dda683ae931aae717b7a8d2e60已经实现了上述的所有适配，但检视代码发现以下问题请解决：

## 已解决问题

1. ~~QueryPaddingSizeFromSocSpec函数内的错误日志换成warning日志~~ ✅ 已修复
2. ~~padding_size根据类型需要进行定义，不需要统一使用int64_t，从而导致反复使用static_cast。如果代码上下文使用size_t就直接使用size_t类型，如果上下文用int64_t就用int64_t，不要求所有都保持统一。另外rtGetSocSpec会保证不会返回负数~~ ✅ 已修复
3. ~~g_cached_padding_size和padding_szie同理定义类型需要和上下文保持一致，避免反复或者减少static_cast。~~ ✅ 已修复
4. ~~问题描述：the nbnc line of the method {NpuMemoryAllocator::Allocate()} is 65, it is over 50 (degraded: 56->65)。规则：超大函数[C++] 想办法优化该超大函数。~~ ✅ 已修复（提取 CalcHbmAllocateSize 函数，Allocate 函数行数 < 50 行）