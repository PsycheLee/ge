# 自定义算子编译工程

## 前置步骤

1. 通过[安装指导](../../README.md)正确安装`toolkit`包, 并正确配置环境变量

## 实现步骤

1. 实现`src`目录下`[your_op].cpp`
    1. 实现继承类 `class MyCustomOp : public EagerExecuteOp`
    2. 注册宏 `REG_AUTO_MAPPING_OP(OP_CLASS)` 注意: OP_CLASS为类名, 命名空间需注意, 因为宏注册时直接将OP_CLASS作为字符串传入作为Key值.
       
2. 执行`bash run.sh`
3. 根据`run.sh`的执行控制台输出添加环境变量至`ASCEND_CUSTOM_OPP_PATH`
    ```shell
   # CUSTOM_INSTALL_PATH 应为 ${CMAKE_SOURCE_DIR}/build_out
   export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_INSTALL_PATH}:$ASCEND_CUSTOM_OPP_PATH
    ```
## 生成产物
- npu_supported_ops.json - 用于TensorflowAdapter加载自定义算子支持
  `${CUSTOM_INSTALL_PATH}/framework/tensorflow/npu_supported_ops.json`
- libcust_opapi.so - 用于GE注册自定义算子
  `${CUSTOM_INSTALL_PATH}/libcust_opapi.so`

## 目录结构

    ```txt
    custom_op/
    ├── src/
    |   └── custom_op.cpp               // sample文件
    ├── CMakeLists.txt                  // cmake文件
    ├── gen_npu_supported_ops_json.sh   // 生成文件脚本
    ├── README.md                       // Readme
    └── run.sh                          // 运行脚本
    ```

## 注意事项
1. 执行完后需要添加环境变量(参照实现步骤3)