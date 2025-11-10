# C++样例使用指导
## 目录结构

```
├── CMakeLists.txt cmake配置文件  
├── README.md  指导  
├── config    
│   ├── add_func.json  用例中add FunctionPp对应的配置文件  
│   ├── add_graph.json  用例中add GraphPp对应的配置文件
│   ├── data_flow_deploy_info.json 用例sample_base中部署位置配置文件   
│   └── invoke_func.json 用例中udf调用nn对应的配置文件  
├── node_builder.h  构造functionPp和GraphPp的公共方法  
└── sample_base.cpp  该样例展示了基本的DataFlow API构图，包含UDF，GraphPp和UDF执行NN推理三种类型节点的构造和执行
```


## 环境要求
参考[环境准备](../../../README.md#环境准备)下载安装驱动/固件/CANN软件包。

## 程序编译
```bash
source {HOME}/Ascend/ascend-toolkit/set_env.sh # "{HOME}/Ascend"为CANN软件包安装目录，请根据实际安装路径进行替换。
mkdir build
cd build
cmake ..
make -j 64
cd ..
```

## 运行样例
下文中numa_config.json文件配置参考[numa_config字段说明及样例](https://www.hiascend.com/document/detail/zh/canncommercial/800/developmentguide/graph/dataflowcdevg/dfdevc_23_0031.html)
```bash
# 可选
export ASCEND_GLOBAL_LOG_LEVEL=3       #0 debug 1 info 2 warn 3 error 不设置默认error级别
export ASCEND_SLOG_PRINT_TO_STDOUT=1   # 日志打屏，不设置日志落盘默认路径
# 必选
source {HOME}/Ascend/ascend-toolkit/set_env.sh # "{HOME}/Ascend"为CANN软件包安装目录，请根据实际安装路径进行替换。
export RESOURCE_CONFIG_PATH=xxx/xxx/xxx/numa_config.json

cd output
./sample_base
```
```

