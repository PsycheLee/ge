# Python样例使用指导
## 目录结构

```
├── README.md      
├── config   
│   ├── data_flow_deploy_info.json 用例sample_udf_python.py中部署位置配置文件  
│   └── sample_pytorch_deploy_info.json 用例sample_pytorch.py中部署位置配置文件  
├── sample_udf_python.py 该样例展示了python dataflow调用udf python的过程 
└── sample_pytorch.py 该样例展示了DataFlow结合pytorch进行模型的在线推理   

```

## 环境准备
- 参考[环境准备](../../../README.md#环境准备)下载安装驱动/固件/CANN软件包；

- python 版本要求：python3.11 具体版本以dataflow wheel包编译时用的python版本为准。如果需要使用不同python版本，可以参考[编译](../../../README.md#编译)重新编译dataflow wheel包，
**请注意：如果存在多个python版本，请使用编译指定python对应的pip进行安装， 如果环境有之前安装的dataflow版本，需要使用`pip uninstall dataflow`命令卸载后再安装。**

- sample_pytorch.py样例依赖pytorch和torchvision包。

## 运行样例
下文中numa_config.json文件配置参考[numa_config字段说明及样例](https://www.hiascend.com/document/detail/zh/canncommercial/800/developmentguide/graph/dataflowcdevg/dfdevc_23_0031.html)
```bash
# 可选
export ASCEND_GLOBAL_LOG_LEVEL=3       #0 debug 1 info 2 warn 3 error 不设置默认error级别
export ASCEND_SLOG_PRINT_TO_STDOUT=1   # 日志打屏，不设置日志落盘默认路径
# 必选
source {HOME}/Ascend/ascend-toolkit/set_env.sh #{HOME}为CANN软件包安装目录，请根据实际安装路径进行替换
export RESOURCE_CONFIG_PATH=xxx/xxx/xxx/numa_config.json

python3.11 sample_udf_python.py
python3.11 sample_pytorch.py
```

