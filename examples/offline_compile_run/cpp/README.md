# 样例使用指导

## 1、功能描述

本样例演示离线图编译执行的流程，关于编译图为离线模型更多信息，请参考 [生成离线模型](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/graph/graphdevg/atlasag_25_0030.html)。

## 2、目录结构

```text
cpp/
├── CMakeLists.txt
├── main.cpp                 // 编译与 ACL 推理入口（子命令）
├── run_sample.sh
├── README.md
└── src/
    ├── CMakeLists.txt
    ├── common.h / common.cpp     // 推理 I/O、示例输入与 Add/Mul 离线图构建
    ├── single_model/             // 单模型编译与推理
    └── bundle_model/             // Bundle 编译与推理
```

## 3、使用方法

### 3.1、准备cann包
- 通过 [安装指导](../../../docs/quick_install.md) 中“方式三：手动安装软件包 > 场景1：体验master版本能力或基于master版本进行开发”，正确安装`toolkit`和`ops`包
- 设置环境变量 (假设包安装在/usr/local/Ascend/)
```
source /usr/local/Ascend/cann/set_env.sh 
```

### 3.2 可执行程序子命令

在 `cpp` 目录下完成构建后，可直接调用：

```bash
./build/offline_compile_sample build-model [--soc-version Ascend910B1]
./build/offline_compile_sample build-bundle [--soc-version Ascend910B1]
./build/offline_compile_sample run-infer
./build/offline_compile_sample run-bundle-infer
```

### 3.3 使用 run_sample.sh（推荐）

```bash
cd cpp
bash run_sample.sh -t sample_and_run
bash run_sample.sh -t sample_and_run_bundle
```

指定 SOC（仅编译步骤有效）：

```bash
bash run_sample.sh -s Ascend910B1 -t sample_and_run
```

仅编译或仅推理：

```bash
bash run_sample.sh -t build_model
bash run_sample.sh -t run_infer
bash run_sample.sh -t build_bundle_model
bash run_sample.sh -t run_bundle_infer
```

成功时脚本末尾输出：`[Success] sample 执行成功`。

生成文件：`add_sample.om`、`bundle_sample.om`（与 Python 样例同名，勿混用目录）。

## 4、说明

- **离线图编译**：`aclgrphBuildInitialize` → `aclgrphBuildModel` / `aclgrphBundleBuildModel` → `aclgrphSaveModel` / `aclgrphBundleSaveModel` → `aclgrphBuildFinalize`。
- **推理**：`aclmdlLoadFromFile` / `aclmdlBundleLoadFromFile`，输入数据与 Python `common.create_sample_inputs()` 一致（两组 `2x3` float）。
