#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------
set -euo pipefail

# 入参检查
if [[ -z "$1" ]]; then
    echo -e "[ERROR] No source dir provided"
    exit 1
fi
if [[ -z "$2" ]]; then
    echo -e "[ERROR] No destination dir provided"
    exit 1
fi

src=$1
dest_file=$2/npu_supported_ops.json

# 赋予写权限（若文件已存在）
if [ -f "$dest_file" ];then
    chmod u+w $dest_file
fi

# 从源码中提取REG_AUTO_MAPPING_OP注册的算子名
find_op_types() {
  cur_dir=$1
  find ${cur_dir} \( -name "*.cpp" -o -name "*.cc" -o -name "*.h" \) -print \
  | xargs awk '
          /REG_AUTO_MAPPING_OP/ {
              match($0, /REG_AUTO_MAPPING_OP[[:space:]]*\(([^,)]+)/, a)
              gsub(/^[[:space:]]+|[[:space:]]+$/, "", a[1])
              print a[1]
          }
          '| sort -u
}

\# 向json文件添加算子配置
add_ops() {
    name=$1
    isHeavy=$2
    file=$3
    \# 避免重复添加
    grep -w "\"$name\"" ${file} >/dev/null && return
    echo "  \"${name}\": {" >> ${file}
    echo "    \"isGray\": false," >> ${file}
    echo "    \"isHeavy\": ${isHeavy}" >> ${file}
    echo "  }," >> ${file}
}

\# 生成json文件
echo "{" > ${dest_file}
find_op_types ${src} | while IFS= read -r op; do
    echo "[INFO] Add op: ${op}"
    add_ops ${op} "false" ${dest_file}
done
echo "}" >> ${dest_file}

\# 移除最后一行的逗号（JSON格式要求）
file_count=$(cat ${dest_file} | wc -l)
line=$(($file_count-1))
sed -i "${line}{s/,//g}" ${dest_file}

\# 设置文件权限
chmod 640 "${dest_file}"
echo "[INFO] Succeed generated ${dest_file}"

exit 0
```

\##\## 7. 编译运行脚本：`run.sh`
```bash
\#!/bin/bash
\# -----------------------------------------------------------------------------------------------------------
\# Copyright (c) 2025 Huawei Technologies Co., Ltd.
\# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
\# CANN Open Software License Agreement Version 2.0 (the "License").
\# -----------------------------------------------------------------------------------------------------------
set -euo pipefail

\# 1. 编译GE自定义算子
BUILD_DIR="build"
rm -rf ${BUILD_DIR} && mkdir -p ${BUILD_DIR}
echo "[INFO] Compile GE custom op..."
cmake -S . -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD_DIR} -j$(nproc)
cmake --install ${BUILD_DIR}

\# 2. 编译TF自定义算子
echo "[INFO] Compile TF custom op..."
cd tensorflow && bash build_tf.sh && cd -

\# 3. 设置环境变量（临时生效，建议写入~/.bashrc）
export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build_out:${ASCEND_CUSTOM_OPP_PATH:-""}
export LD_LIBRARY_PATH=$(pwd)/tensorflow/outputs:${LD_LIBRARY_PATH:-""}

echo "[INFO] All compile completed!"
echo "[INFO] Env: export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build_out:\$ASCEND_CUSTOM_OPP_PATH"
echo "[INFO] Env: export LD_LIBRARY_PATH=$(pwd)/tensorflow/outputs:\$LD_LIBRARY_PATH"
```

\##\## 8. 操作说明：`README.md`
```markdown
\# AscendC Eager模式Kernel直调 - TF/GE自定义算子

\## 前置条件
1. 安装CANN 8.0+（需支持AscendC）：
   ```bash
   source ${HOME}/Ascend/ascend-toolkit/set_env.sh
   ```
2. 安装TensorFlow 1.15/2.6.5（配套昇腾插件）：
   - TF 1.15: https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/850/migration/tfmigr1/
   - TF 2.6.5: https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/850/migration/tfmigr2/
3. 安装AscendC编译工具链（随CANN安装）

\## 操作步骤

\##\# 1. 编译AscendC Kernel为npubin
```bash
\# 进入AscendC Kernel目录
cd ascendc_kernel
\# 编译命令（以昇腾910B为例）
ascendc_compile --kernel=add_kernel.acl --soc_version=Ascend910B --output=add_kernel.npubin
cd -
```

\##\# 2. 编译GE/TF自定义算子
```bash
bash run.sh
```

\##\# 3. 验证算子（TF示例）
```python
import tensorflow as tf
\# 加载TF自定义算子so
tf.load_op_library("./tensorflow/outputs/libascendc_custom_ops.so")

\# 构造输入
x = tf.constant([1.0, 2.0, 3.0], dtype=tf.float32)
y = tf.constant([4.0, 5.0, 6.0], dtype=tf.float32)

\# 运行自定义算子
z = tf.raw_ops.AddAscendC(x=x, y=y)
print("Result:", z.numpy())  \# 预期输出: [5. 7. 9.]
```

\## 关键说明
1. AscendC Kernel编译需指定对应芯片型号（Ascend910B/Ascend310P等）；
2. `ASCEND_CUSTOM_OPP_PATH` 必须包含GE算子so和npu_supported_ops.json路径；
3. TF算子名需与GE侧`REG_AUTO_MAPPING_OP`注册的类名一致；
4. Kernel入参需严格匹配AscendC Kernel签名，内存对齐需符合昇腾要求。
```

\##\# 三、核心注意事项
1. **AscendC Kernel编译**：需使用CANN自带的`ascendc_compile`工具，根据实际芯片型号指定`--soc_version`；
2. **环境变量**：`ASCEND_CUSTOM_OPP_PATH` 是GE加载自定义算子的核心路径，必须包含`build_out`目录；
3. **内存对齐**：Kernel入参结构体需添加`__attribute__((aligned(8)))`/`__attribute__((aligned(4)))`，匹配昇腾设备内存对齐要求；
4. **TF/GE算子名匹配**：TF注册的算子名（AddAscendC）必须与GE侧`REG_AUTO_MAPPING_OP(AddAscendC)`的类名一致，否则无法完成映射；
5. **Npubin路径**：`custom_op.cpp`中`bin_path`需替换为实际AscendC Kernel编译后的npubin路径。\##\# 一、文件目录结构
```
ascendc_eager_custom_op
├── ascendc_kernel
│   └── add_kernel.acl          \# AscendC Kernel实现
├── CMakeLists.txt              \# GE侧编译配置
├── gen_npu_supported_ops_json.sh \# 生成npu_supported_ops.json脚本
├── run.sh                      \# 编译&安装脚本
├── src
│   └── custom_op.cpp           \# GE Eager模式算子实现（AscendC Kernel直调）
├── tensorflow
│   ├── add_ascendc_tf.cc       \# TF算子注册
│   └── build_tf.sh             \# TF侧so编译脚本
└── README.md                   \# 操作说明
```

\##\# 二、核心文件实现

\##\## 1. AscendC Kernel实现：`ascendc_kernel/add_kernel.acl`
```c
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */
\#include "hccl/hccl.h"
\#include "ascendc/ascendc.h"
\#include "ascendc/api.h"

// 向量加法AscendC Kernel
extern "C" __aicore__ void AddKernel(
    uint32_t block_idx,          // block索引
    uint32_t block_num,          // block总数
    const void *x_ptr,           // 输入x指针
    const void *y_ptr,           // 输入y指针
    void *z_ptr,                 // 输出z指针
    uint32_t n_elements,         // 元素总数
    uint32_t block_size = 1024   // 单block处理元素数
) {
    // 计算当前block处理的起始偏移
    uint32_t start = block_idx * block_size;
    uint32_t end = min(start + block_size, n_elements);

    // 向量加法计算
    for (uint32_t i = start; i < end; i++) {
        static_cast<float*>(z_ptr)[i] = static_cast<const float*>(x_ptr)[i] + static_cast<const float*>(y_ptr)[i];
    }
}

// Kernel元信息注册
extern "C" __aicore__ AscendCKernelInfo AddKernelInfo = {
    .kernelName = "AddKernel",
    .kernelFunc = AddKernel,
    .blockDim = 0,  // 运行时动态指定
    .threadDim = 0
};
```

\##\## 2. GE Eager模式算子实现：`src/custom_op.cpp`
```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */
\#include <cmath>
\#include <fstream>
\#include "graph/custom_op.h"
\#include "acl/acl_rt.h"

using namespace ge;

// 从npubin文件加载二进制数据
std::vector<char> LoadNpubin(const std::string &filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    std::cerr << "[ERROR] Load npubin failed: " << filePath << std::endl;
    return {};
  }
  file.seekg(0, std::ios::end);
  const size_t size = file.tellg();
  file.seekg(0, std::ios::beg);

  if (size == 0) {
    std::cerr << "[ERROR] Npubin file is empty: " << filePath << std::endl;
    return {};
  }

  std::vector<char> buffer(size);
  file.read(buffer.data(), size);

  if (!file && !file.eof()) {
    std::cerr << "[ERROR] Read npubin failed: " << filePath << std::endl;
    return {};
  }
  return buffer;
}

// AscendC Kernel直调的Eager算子实现
class AddAscendC : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    // 1. 加载AscendC编译后的npubin（需提前编译AddKernel为npubin）
    const char *bin_path = "./ascendc_kernel/add_kernel.npubin"; // 替换为实际npubin路径
    std::vector<char> bin_data = LoadNpubin(bin_path);
    if (bin_data.empty()) {
      return GRAPH_FAILED;
    }

    // 2. 加载二进制文件获取Kernel句柄
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption load_opt;
    aclrtBinaryLoadOptions load_opts;

    load_opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    load_opt.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    load_opts.numOpt = 1;
    load_opts.options = &load_opt;

    aclError ret = aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), &load_opts, &bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryLoadFromData failed, ret=" << ret << std::endl;
      return GRAPH_FAILED;
    }

    ret = aclrtBinaryGetFunction(bin_handle, "AddKernel", &func_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryGetFunction failed, ret=" << ret << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 3. 获取输入/输出Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    if (input_x == nullptr || input_y == nullptr) {
      std::cerr << "[ERROR] Get input tensor failed" << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 4. 申请输出Tensor内存
    const gert::StorageShape &output_shape = input_x->GetShape();
    size_t tensor_size = input_x->GetSize();
    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type, tensor_size);
    if (output_z == nullptr) {
      std::cerr << "[ERROR] Malloc output tensor failed" << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 5. 计算Grid/Block维度
    const int32_t BLOCK_SIZE = 1024;
    int64_t n_elements = input_x->GetShapeSize();
    int32_t grid_x = std::ceil(static_cast<double>(n_elements) / BLOCK_SIZE);
    int32_t grid_y = 1;
    int32_t grid_z = 1;
    uint32_t block_num = grid_x * grid_y * grid_z;

    // 6. 构造Kernel入参（严格匹配AscendC Kernel签名）
    struct __attribute__((packed)) KernelArgs {
        void *sync_block_lock __attribute__((aligned(8)));
        void *workspace_addr __attribute__((aligned(8)));
        const void *x_ptr __attribute__((aligned(8)));   // 自定义入参1: x指针
        const void *y_ptr __attribute__((aligned(8)));   // 自定义入参2: y指针
        void *z_ptr __attribute__((aligned(8)));         // 自定义入参3: z指针
        uint32_t n_elements __attribute__((aligned(4))); // 自定义入参4: 元素总数
        uint32_t block_size __attribute__((aligned(4))); // 自定义入参5: 单block大小
        int32_t grid_x __attribute__((aligned(4)));      // grid维度
        int32_t grid_y __attribute__((aligned(4)));
        int32_t grid_z __attribute__((aligned(4)));
    } args = {
        nullptr, nullptr,
        input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr(),
        static_cast<uint32_t>(n_elements), BLOCK_SIZE,
        grid_x, grid_y, grid_z
    };

    // 7. 获取Stream并启动Kernel
    void *stream = ctx->GetStream();
    ret = aclrtLaunchKernelWithHostArgs(
        func_handle, block_num, stream, nullptr,
        &args, sizeof(args), nullptr, 0
    );
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] Launch kernel failed, ret=" << ret << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 8. 卸载二进制文件
    ret = aclrtBinaryUnLoad(bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryUnLoad failed, ret=" << ret << std::endl;
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }
};

// 注册GE Eager算子（Key需与TF算子名一致）
REG_AUTO_MAPPING_OP(AddAscendC);
```

\##\## 3. GE编译配置：`CMakeLists.txt`
```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ascendc_eager_custom_op)

\# 读取Ascend环境变量
set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
if(NOT ASCEND_PATH)
    set(ASCEND_PATH $ENV{ASCEND_ROOT_PATH})
endif()
if(NOT ASCEND_PATH)
    set(ASCEND_PATH "/usr/local/Ascend")
endif()

set(INCLUDE_DIR ${ASCEND_PATH}/include)
aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC_LIST)

\# 编译选项
set(common_compile_options
    -std=c++17
    -Wall
    -fPIC
)

set(common_compile_definitions
    _GLIBCXX_USE_CXX11_ABI=0
)

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

\# 编译GE自定义算子so
add_library(${PROJECT_NAME} SHARED ${SRC_LIST})
set_target_properties(${PROJECT_NAME} PROPERTIES
    OUTPUT_NAME cust_opapi
    LINKER_LANGUAGE CXX
)

target_compile_options(${PROJECT_NAME} PRIVATE ${common_compile_options})
target_compile_definitions(${PROJECT_NAME} PRIVATE ${common_compile_definitions})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${INCLUDE_DIR}
    ${INCLUDE_DIR}/graph
    ${INCLUDE_DIR}/register
    ${INCLUDE_DIR}/external
)

target_link_directories(${PROJECT_NAME} PRIVATE ${ASCEND_PATH}/lib64/)
target_link_libraries(${PROJECT_NAME} PRIVATE
    -Wl,--no-as-needed
    ascendcl
    lowering
    -Wl,--as-needed
)

\# 生成npu_supported_ops.json
function(add_npu_support_target)
    cmake_parse_arguments(NPUSUP "" "TARGET;OPS_INFO_DIR;OUT_DIR" "" ${ARGN})
    set(IN_DIR ${NPUSUP_OPS_INFO_DIR})
    set(OUT_DIR ${NPUSUP_OUT_DIR}/framework/tensorflow)

    file(GLOB_RECURSE CODE_FILES "${IN_DIR}/*")
    add_custom_command(
        OUTPUT ${OUT_DIR}/npu_supported_ops.json
        COMMAND mkdir -p ${OUT_DIR}
        COMMAND bash ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh ${IN_DIR} ${OUT_DIR}
        DEPENDS ${CODE_FILES} ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh
        COMMENT "Generating NPU supported ops JSON"
    )

    add_custom_target(${NPUSUP_TARGET} ALL DEPENDS ${OUT_DIR}/npu_supported_ops.json)
endfunction()

\# 安装路径
set(CUSTOM_INSTALL_PATH ${CMAKE_SOURCE_DIR}/build_out)
set(OPS_INFO_PATH ${CMAKE_SOURCE_DIR}/src)

add_npu_support_target(
    TARGET npu_supported_ops
    OPS_INFO_DIR ${OPS_INFO_PATH}
    OUT_DIR ${CUSTOM_INSTALL_PATH}
)

\# 安装so和json
install(
    TARGETS ${PROJECT_NAME}
    DESTINATION ${CUSTOM_INSTALL_PATH}
)

install(CODE "
    message(STATUS \"\")
    message(STATUS \"===================================================\")
    message(STATUS \"Installation completed!\")
    message(STATUS \"Generated files:\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/framework/tensorflow/npu_supported_ops.json\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/libcust_opapi.so\")
    message(STATUS \"Set env: export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_INSTALL_PATH}:\$ASCEND_CUSTOM_OPP_PATH\")
")
```

\##\## 4. TF算子注册：`tensorflow/add_ascendc_tf.cc`
```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */
\#include "tensorflow/core/framework/op.h"
\#include "tensorflow/core/framework/op_kernel.h"
\#include "tensorflow/core/framework/shape_inference.h"
\#include "tensorflow/core/framework/common_shape_fns.h"

using namespace tensorflow;

// 注册TF自定义算子（名称需与GE注册的AddAscendC匹配）
REGISTER_OP("AddAscendC")
    .Input("x: T")                // 输入x（float类型）
    .Input("y: T")                // 输入y（float类型）
    .Output("z: T")               // 输出z（float类型）
    .Attr("T: {float}")           // 仅支持float类型
    .SetShapeFn(shape_inference::BroadcastBinaryOpShapeFn); // 形状推断

// TF CPU端占位实现（仅用于入图，实际运行在NPU）
class AddAscendCOp : public OpKernel {
public:
    explicit AddAscendCOp(OpKernelConstruction* context) : OpKernel(context) {}

    void Compute(OpKernelContext* context) override {
        // 禁止CPU运行，强制走NPU
        OP_REQUIRES(context, false,
            errors::Unimplemented("AddAscendCOp only supports NPU device!"));
    }
};

// 注册CPU Kernel（TF入图必需，实际运行由GE接管）
REGISTER_KERNEL_BUILDER(Name("AddAscendC").Device(DEVICE_CPU), AddAscendCOp);
```

\##\## 5. TF编译脚本：`tensorflow/build_tf.sh`
```bash
\#!/bin/bash
\# ----------------------------------------------------------------------------
\# Copyright (c) 2025 Huawei Technologies Co., Ltd.
\# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
\# CANN Open Software License Agreement Version 2.0 (the "License").
\# ----------------------------------------------------------------------------
set -euo pipefail

\# 脚本所在目录
SCRIPT_DIR=$(cd $(dirname $0); pwd)
cd ${SCRIPT_DIR} || exit 1

\# 输出目录
OUTPUT_DIR="./outputs"
rm -rf ${OUTPUT_DIR} && mkdir -p ${OUTPUT_DIR}

\# 获取TF编译参数
TF_CFLAGS=$(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))')
TF_LFLAGS=$(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))')

\# 编译TF自定义算子so
g++ -std=c++14 -shared \
    add_ascendc_tf.cc \
    -o ${OUTPUT_DIR}/libascendc_custom_ops.so \
    -fPIC ${TF_CFLAGS} ${TF_LFLAGS} \
    -O2 -Wall

echo "[INFO] TF custom op so generated: ${OUTPUT_DIR}/libascendc_custom_ops.so"
```

\##\## 6. 生成npu_supported_ops.json脚本：`gen_npu_supported_ops_json.sh`
```bash
\#!/bin/bash
\# -----------------------------------------------------------------------------------------------------------
\# Copyright (c) 2025 Huawei Technologies Co., Ltd.
\# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
\# CANN Open Software License Agreement Version 2.0 (the "License").
\# -----------------------------------------------------------------------------------------------------------
set -euo pipefail

\# 入参检查
if [[ -z "$1" ]]; then
    echo -e "[ERROR] No source dir provided"
    exit 1
fi
if [[ -z "$2" ]]; then
    echo -e "[ERROR] No destination dir provided"
    exit 1
fi

src=$1
dest_file=$2/npu_supported_ops.json

\# 赋予写权限（若文件已存在）
if [ -f "$dest_file" ];then
    chmod u+w $dest_file
fi

\# 从源码中提取REG_AUTO_MAPPING_OP注册的算子名
find_op_types() {
  cur_dir=$1
  find ${cur_dir} \( -name "*.cpp" -o -name "*.cc" -o -name "*.h" \) -print \
  | xargs awk '
          /REG_AUTO_MAPPING_OP/ {
              match($0, /REG_AUTO_MAPPING_OP[[:space:]]*\(([^,)]+)/, a)
              gsub(/^[[:space:]]+|[[:space:]]+$/, "", a[1])
              print a[1]
          }
          '| sort -u
}

# 向json文件添加算子配置
add_ops() {
    name=$1
    isHeavy=$2
    file=$3
    # 避免重复添加
    grep -w "\"$name\"" ${file} >/dev/null && return
    echo "  \"${name}\": {" >> ${file}
    echo "    \"isGray\": false," >> ${file}
    echo "    \"isHeavy\": ${isHeavy}" >> ${file}
    echo "  }," >> ${file}
}

# 生成json文件
echo "{" > ${dest_file}
find_op_types ${src} | while IFS= read -r op; do
    echo "[INFO] Add op: ${op}"
    add_ops ${op} "false" ${dest_file}
done
echo "}" >> ${dest_file}

# 移除最后一行的逗号（JSON格式要求）
file_count=$(cat ${dest_file} | wc -l)
line=$(($file_count-1))
sed -i "${line}{s/,//g}" ${dest_file}

# 设置文件权限
chmod 640 "${dest_file}"
echo "[INFO] Succeed generated ${dest_file}"

exit 0
