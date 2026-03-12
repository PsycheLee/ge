# SO文件对比分析指南

## 1. 大小分析 - size命令

### 目的
对比两个so的各段大小，找出差异最大的段

### 命令
```bash
# 分别查看
size libes_ut_test.so
size libes_ut_test_single.so

# 对比
size libes_ut_test.so libes_ut_test_single.so
```

### 输出含义
```
   text    data    bss     dec     hex  filename
 494221    1968   36808  532997   82205  libes_ut_test.so
 178342    1800    1392  181534   2c51e  libes_ut_test_single.so
```

- **text**: 代码段
- **data**: 已初始化全局变量
- **bss**: 未初始化全局变量
- **dec**: 十进制总大小
- **hex**: 十六进制总大小

### 分析重点
text段差异最大（494221 vs 178342），需要进一步分析

---

## 2. 符号分析 - nm命令

### 目的
对比符号数量和名称，找出消失的符号

### 命令
```bash
# 统计代码段符号数量
nm libes_ut_test.so | grep -E " T | t " | wc -l

# 查看只在多文件模式中存在的符号
comm -23 <(nm libes_ut_test.so | grep -E " T | t " | awk '{print $3}' | sort) \
          <(nm libes_ut_test_single.so | grep -E " T | t " | awk '{print $3}' | sort)
```

### nm输出符号类型
- **T**: 全局代码符号（可被其他文件引用）
- **t**: 局部代码符号（文件内可见）
- **D/d**: 数据符号
- **U**: 未定义符号（引用外部）

### 分析发现
多文件模式有154个符号，单文件模式只有43个符号
消失的符号是 `_GLOBAL__sub_I_xxx.cpp`

---

## 3. 符号性质分析

### 目的
理解消失符号的含义

### 命令
```bash
# 查看特定符号
nm libes_ut_test.so | grep "_GLOBAL__sub_I"

# 统计全局构造函数数量
nm libes_ut_test.so | grep "_GLOBAL__sub_I" | wc -l
nm libes_ut_test_single.so | grep "_GLOBAL__sub_I" | wc -l
```

### _GLOBAL__sub_I_ 符号含义
这是GCC生成的全局构造函数，每个编译单元(.cpp)都会生成一个

---

## 4. 反汇编分析 - objdump命令

### 目的
查看全局构造函数具体在做什么

### 命令
```bash
# 反汇编特定函数
objdump -d libes_ut_test.so | grep -A 30 "_GLOBAL__sub_I_es_Add.cpp"

# 查看静态初始化函数
objdump -d libes_ut_test.so | grep -B 5 -A 50 "__static_initialization_and_destruction_0ii"
```

### 分析要点
全局构造函数调用静态初始化代码，包括：
- `std::vector` 构造
- `__cxa_atexit` 注册析构函数
- 全局常量初始化（UNKNOWN_SHAPE、UNKNOWN_RANK等）

---

## 5. 根因分析

### 问题
为什么多文件模式代码段大这么多？

### 答案
```
多文件模式（28个cpp）：
├── 每个cpp包含相同头文件
├── 头文件中有全局常量
├── 每个cpp生成一个全局构造函数
└── 每个全局构造函数包含完整初始化代码
    = 28 × 初始化代码 = 494221字节

单文件模式（1个all_in_one.cpp）：
├── 只有1个编译单元
├── 全局常量只初始化一次
└── 1 × 初始化代码 = 178342字节
```

---

## 6. 常用命令速查

```bash
# 查看so大小
size file.so

# 查看符号
nm file.so
nm -C file.so              # demangle符号名
nm -D file.so              # 只看动态符号

# 反汇编
objdump -d file.so          # 反汇编代码段
objdump -t file.so          # 显示符号表
objdump -T file.so          # 显示动态符号表

# 查看依赖
ldd file.so

# 查看字符串
strings file.so | grep "pattern"

# 查看段信息
readelf -S file.so

# 查看重定位
readelf -r file.so
```
