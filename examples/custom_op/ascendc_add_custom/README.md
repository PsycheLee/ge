# README

# 1. 自定义算子编译工程

## 1.1 前置步骤

1. 安装 CANN 软件，进入昇腾官网：[https://www.hiascend.com/document](https://www.hiascend.com/document)，选择“CANN 软件安装”，进行 CANN 软件包安装，软件包安装完成后，需设置环境变量才能生效，请用户根据 set\_env.sh 的实际路径执行如下命令。

   ```bash
   source ${HOME}/Ascend/ascend-toolkit/set_env.sh
   ```

   注：如果用户未指定安装路径，则软件会安装到默认路径下，默认安装路径如下。root 用户：`/usr/local/Ascend`​，非 root 用户：`${HOME}/Ascend`，\${HOME}为当前用户目录。 上述环境变量配置只在当前窗口生效，用户可以按需将以上命令写入环境变量配置文件（如.bashrc 文件）。
2. 安装 Pytorch 及 torch\_npu：可参照：[https://www.hiascend.com/document/detail/zh/Pytorch/730/configandinstg/instg/docs/zh/installation_guide/installation_description.md](https://www.hiascend.com/document/detail/zh/Pytorch/730/configandinstg/instg/docs/zh/installation_guide/installation_description.md)，进行 Pytorch 及 torch\_npu 的安装

## 1.2 实现步骤

1. 生成算子 kernel 的 npubin 文件，以 AddCustom 算子为例，其 kernel 的实现见：`custom_op/ascnedc_add_custom/add_custom_kernel/add_custom_kernel.py`，执行该文件以生成 npubin

   ```bash
   cd your_path/custom_op/ascendc_add_custom/add_custom_kernel
   python3 add_custom_kernel.py
   ```

   命令执行完成后，若无报错信息，则表明 npubin 已经生成，其生成路径默认在 `~/.ascendc/cache`​，实际使用过程中，可以通过 `ASCENDC_CACHE_DIR` 这个环境变量来指定 npubin 的生成位置
2. 提供 TF 的入图交付件，其实现如下，其路径为：`custom_op/ascendc_add_custom/pytorch/add_custom_pt.cc`​，可执行同级目录下的 `build.sh` 进行编译

   ```cpp
   bash build_tf.sh
   ```

   执行完成后，会在当前路径下生成：`./outputs/libcustom_ops.so`
3. 实现 GE 的入图交付件，路径为：`custom_op/ascendc_add_custom/src/custom_op.cc`

   1. 实现继承类 `class AddCustom : public EagerExecuteOp`
   2. 注册宏 `REG_AUTO_MAPPING_OP(OP_CLASS)` ：注意: OP_CLASS 为类名, 命名空间需注意, 因为宏注册时直接将 OP_CLASS 作为字符串传入作为 Key 值.
   3. 执行 `bash run.sh`
   4. 根据 `run.sh`​ 的执行控制台输出添加环境变量至 `ASCEND_CUSTOM_OPP_PATH`

      ```shell
      # CUSTOM_INSTALL_PATH 应为 ${CMAKE_SOURCE_DIR}/build_out,以当前用例为例，CMAKE_SOURCE_DIR为custom_op/triton_add_custom
      export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_INSTALL_PATH}:$ASCEND_CUSTOM_OPP_PATH
      ```
4. 测试脚本路径：`custom_op/ascendc_add_custom/script/run_add_custom_pt.py`，执行如下命令

   ```bash
   cd your_path/custom_op/ascendc_add_custom/script/
   python3 run_add_custom_pt.py &> pt_add.log
   grep "The result of pt and ac is" pt_add.log
   ```

   屏幕上若显示：`The result of pt and ac is the same.` 则表示用例执行成功

## 1.3 生成产物

- ​`libcustom_ops.so`​-用于将自定义算子入 TensorFlow 图  
  ​`${CUSTOM_INSTALL_PATH}/tensorflow/output/libcustom_ops.so`
- npu_supported_ops.json - 用于 TensorflowAdapter 加载自定义算子支持  
  ​`${CUSTOM_INSTALL_PATH}/framework/tensorflow/npu_supported_ops.json`
- libcust_opapi.so - 用于 GE 注册自定义算子  
  ​`${CUSTOM_INSTALL_PATH}/libcust_opapi.so`

## 1.4 目录结构

```txt
triton_add_custom/
├── add_custom_kernel/          # AscendC Kernel
│   └── add_custom_kernel.acl   # 加法算子AscendC实现
├── pytorch/                    # PyTorch算子封装
│   ├── add_custom_pt.cpp       # PyTorch自定义算子接口
│   └── build_pt.sh             # PyTorch算子编译脚本
├── script/                     # 测试脚本
│   └── run_add_custom_pt.py    # PyTorch测试脚本
├── src/                        # GE入图实现
│   └── custom_op.cpp           # AscendC Kernel Eager直调
├── CMakeLists.txt              # 编译配置
├── gen_npu_supported_ops_json.sh # PyTorch算子列表生成
├── run.sh                      # GE交付件编译脚本
└── README.md                   # 使用说明
```

### 四、使用流程
1. 配置昇腾环境（CANN + AscendC + PyTorch/npu）；
2. 编译AscendC Kernel → 编译PyTorch算子 → 编译GE交付件；
3. 运行测试脚本验证结果一致性。

### 五、注意事项
1. AscendC编译需使用昇腾官方工具链，需确保`ascendc`命令在PATH中；
2. PyTorch的CXX_ABI需与编译时一致（本示例使用`_GLIBCXX_USE_CXX11_ABI=0`）；
3. 若使用A3/Ascend 910B等芯片，需调整Kernel中的分块策略（block size）；
4. 环境变量`ASCEND_CUSTOM_OPP_PATH`必须配置，否则GE无法加载自定义算子。


