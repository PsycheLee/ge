# compilable_add_custom（自定义算子在线编译与序列化 demo）

本样例展示一条最小可运行链路：

1. 在 `ge/` 中编译生成 `libcust_opapi.so`
2. 在 `ir/demo.cc` 中构建 AIR 图
3. 通过 `atc` 将 `.air` 转换为 `.om`
4. 通过 `model_exec` 可执行程序加载并执行 `.om`

与 `portable_add_custom` 的区别在于：本样例中的自定义算子实现类同时继承了 `CompilableOp` 和 `PortableOp`，会在编译阶段调用 `aclrtc` 在线编译 kernel，并将生成的设备侧二进制序列化进 OM。

## 目录结构

```text
compilable_add_custom
├── CMakeLists.txt
├── README.md
├── run.sh
├── ge
│   ├── add_custom_kernel.asc // 在线编译时读取的 kernel 源码文件
│   ├── custom_op.cpp      // 执行/编译/序列化逻辑，编入 libcust_opapi.so
│   └── infershape.cpp     // shape/type 推导注册逻辑，编入 libcust_opapi.so
├── ir
│   └── demo.cc            // 构图并导出 single_add.air
└── model_exec
    └── main.cc            // 加载 OM 并执行
```

## 前置依赖

- 已正确安装并配置 CANN 环境，例如执行过 `source ${ASCEND_HOME_PATH}/set_env.sh`
- `ASCEND_HOME_PATH` 已设置
- `cmake`、`g++` 可用
- `atc` 命令可用
- 当前环境具备 ACL/GE/Graph 相关头文件与库

## 生成产物

- `output/libcust_opapi.so`：GE/ATC 使用的自定义算子交付件，内含执行逻辑与 infer shape/type 注册逻辑
- `output/add_custom_kernel.asc`：随交付件一起放置的 kernel 源码，供 `Compile()` 在运行时读取
- `output/single_add.air`：IR demo 生成的 AIR 图
- `output/single_add.om`：ATC 转换生成的 OM 模型
- `build/compilable_add_demo_ir`：AIR 导出程序
- `build/compilable_add_model_exec`：OM 执行程序

## 编译

在 `examples/custom_op/compilable_add_custom` 目录下执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
cmake --install build
```

说明：

- `libcust_opapi.so` 会输出到 `output/`
- `ge/custom_op.cpp` 和 `ge/infershape.cpp` 会一起编译进同一个 `libcust_opapi.so`
- `compilable_add_demo_ir` 与 `compilable_add_model_exec` 会输出到 `build/`
- `run.sh` 会在此基础上继续完成 AIR 导出、ATC 转 OM 和模型执行

## CMakeLists 说明

[CMakeLists.txt](/home/ekoxier/Code/ge/examples/custom_op/compilable_add_custom/CMakeLists.txt) 中补充了几类注释，便于后续维护：

- 开头的 `option(...)` 注释说明 3 个 target 的职责边界
- `PROJECT_OUTPUT_DIR` 注释说明为什么将 so、air、om 统一放在 `output/`
- `ASCEND_HOME_PATH_OVERRIDE` 注释说明 CANN 路径的来源与覆盖方式
- 每个 target 前面的注释说明该 target 在完整链路中的位置
- `cust_opapi` 前面的注释说明为什么把 `custom_op.cpp` 与 `infershape.cpp` 合并进同一个 so
- `install(...)` 前的注释说明安装路径为什么仍然落到 `output/`

## 执行步骤

### 1. 一键执行完整流程

推荐直接执行：

```bash
bash run.sh
```

`run.sh` 默认执行以下步骤：

1. 检查 `ASCEND_HOME_PATH`
2. 执行 CMake configure/build/install
3. 进入 `output/` 目录运行 `compilable_add_demo_ir`，生成 `single_add.air`
4. 调用 `atc` 将 `single_add.air` 转成 `single_add.om`
5. 将 `single_add.om` 复制为 `build/add_model.om`
6. 进入 `build/` 目录执行 `./compilable_add_model_exec`

其中第 4 步已经直接集成在 `run.sh` 内部，会自动将 `ASCEND_CUSTOM_OPP_PATH` 追加为 `output/`，以便 ATC 加载同目录下的 `libcust_opapi.so`。

### 1.1 `run.sh` 执行后会产出的文件

`run.sh` 主要会生成或覆盖以下产物：

- `output/libcust_opapi.so`
  GE/ATC 使用的自定义算子交付件，由 `ge/custom_op.cpp` 与 `ge/infershape.cpp` 一起编译并安装得到。
- `output/add_custom_kernel.asc`
  从 `ge/add_custom_kernel.asc` 同步到 `output/` 的 kernel 源码文件，供 `libcust_opapi.so` 在 `Compile()` 阶段按同目录路径读取。
- `output/single_add.air`
  由 `build/compilable_add_demo_ir` 导出的 AIR 图文件，是 ATC 的输入。
- `output/single_add.om`
  由 `run.sh` 内部调用 `atc` 生成的 OM 模型文件，是最终待执行模型。
- `build/compilable_add_demo_ir`
  AIR 导出可执行程序，由 `ir/demo.cc` 编译得到。
- `build/compilable_add_model_exec`
  OM 执行可执行程序，由 `model_exec/main.cc` 编译得到。
- `build/add_model.om`
  从 `output/single_add.om` 复制得到的运行时模型文件，仅用于适配当前 `model_exec/main.cc` 固定读取 `./add_model.om` 的方式。

除上述业务相关产物外，`build/` 目录下还会包含 CMake 自身生成的构建文件，例如 `CMakeCache.txt`、`CMakeFiles/`、`Makefile` 等；这些属于构建中间文件，不参与 ATC 转换和模型执行链路本身。

### 2. 手动分步执行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
cmake --install build

cd output
../build/compilable_add_demo_ir
cd ..

bash run.sh --atc-only

cp output/single_add.om build/add_model.om
cd build
./compilable_add_model_exec
cd ..
```

之所以需要复制为 `build/add_model.om`，是因为当前 [main.cc](/home/ekoxier/Code/ge/examples/custom_op/compilable_add_custom/model_exec/main.cc) 默认读取的是当前工作目录下的 `./add_model.om`。

如果只想单独执行 AIR -> OM，也可以直接运行：

```bash
bash run.sh --atc-only
```

若模型执行成功，终端会打印类似如下信息：

```text
[INFO] Model executed successfully!
[INFO] First element of output: 2.000000
```

## 关键代码说明

- `ge/custom_op.cpp`
  - 注册 `AddCustom`
  - 在 `Compile` 中按 `libcust_opapi.so` 同目录读取 `add_custom_kernel.asc`
  - 读取到源码后通过 `aclrtcCreateProg/aclrtcCompileProg` 在线编译 kernel
  - 在 `Serialize/Deserialize` 中序列化、反序列化编译产物
  - 在 `Execute` 中加载设备侧二进制并发起 kernel 执行
- `ge/infershape.cpp`
  - 提供 `AddCustom` 对应的 shape/type 推导与相关注册逻辑
  - 与 `ge/custom_op.cpp` 一起编译进同一个 `libcust_opapi.so`
- `ge/add_custom_kernel.asc`
  - 保存实际传给 `aclrtc` 的 kernel 源码，便于单独维护和查看
- `ir/demo.cc`
  - 构造一个简单的 `Add` 图并导出为 `single_add.air`
- `model_exec/main.cc`
  - 使用 ACL 初始化、加载 OM、准备输入输出并执行模型

## 备注

- 当前 `run.sh` 直接固定 `soc_version=Ascend910B1`，如需适配其他产品请按实际环境调整。
- 当前 `run.sh` 已经兼容 `model_exec/main.cc` 固定读取 `add_model.om` 的约束。
- 当前 `run.sh` 会自动将 `ASCEND_CUSTOM_OPP_PATH` 追加为 `output/`。
