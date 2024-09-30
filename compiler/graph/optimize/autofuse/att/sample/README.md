# ATT(Ascend Tiling Tools) 端到端流程Sample
## 介绍
ATT提供一套端到端流程的验证工程，用户可以将工程部署到自己指定的目录，并基于该工程进行算子ATT自动生成的开发/验证，以下是工程的目录及使用流程介绍。
## 目录介绍
```angular2html
├── depends                 # 依赖的其他文件
├── examples                # 样例文件
├── gen_data_st             # 用于验证TilingFunc生成数据的ST工程，可以在gen code后由用户修改
├── gen_code_st             # 用于生成TilingFunc的ST工程
├── user_inc                # 用户需要修改的头文件
├── user_src                # 用户需要修改的构图代码
```
## 前置依赖
### 编译第三方开源库
在软件编译前，需要进行第三方软件库的编译，可以直接调用
```shell
bash build_third_party.sh
```
### 编译ATT库
先确认本地ATT库的正确性，并编译出库文件（Sample工程会依赖该库文件）,在ATT仓根目录下执行：
```shell
cd att/test
bash run_test.sh -s -ascir
```
会编译出ATT的库，并执行相应的ST。
## 部署ATT端到端工程
前置依赖准备好后，可以将ATT的端到端流程的Sample部署到指定的目录${output_path}，在ATT仓根目录下执行：
```shell
cd att/sample
bash install.sh ${output_path}
```
## 构建ST工程
完成ATT端到端工程的部署后，即可基于端到端工程进行开发及验证。
### （可选）自定义算子注册
ATT本身提供了部分内置的基本算子，若用户需要扩展算子的使用，需要基于att/sample/user_src/custom_ascir.cpp注册自定义算子。
### （可选）自定义性能公式
ATT本身提供了部分内置的性能公式，若用户需要自定义AscendC API类型，应同步增加性能公式的注册，需要基于att/sample/user_src/custom_api_perf.cpp注册算子的自定义性能公式扩展算子的性能公式表达。
### Ascend构图
ascir(Ascend IR)用于描述AscendC算子内部数据流/调度逻辑(轴的切分/合并/轴的执行顺序等信息)/内存分配（Buffer分配）等信息。当前ascir提供了一套构图接口，支持AscendC算子分别进行数据流/Tiling切分策略/Buffer分配三个阶段的构图。
工程中构图文件位于user_src/custom_ascend_graph.cpp，构图可以参考examples里的示例。
### 构建ATT Tiling工程
用户完成Ascend构图后，就可以对工程进行编译构建，在sample目录下执行：
```shell
bash build.sh --build_type=gen --target=code
```
注意1：当前工程提供demo，使用命令:
```shell
bash build.sh --example=flash_attention --build_type=gen --target=code
```
可以拷贝demo程序并生成工程。
编译构建用于生成tiling_func.cpp/tiling_data.h及验证结果需要的input_shapes.json及tiling_func_st.cpp到st_project目录内。
### （可选）二次加工TilingFunc
用户可以按照自己的需要自行修改ATT生成的TilingFunc(tiling_func.cpp及tiling_data.h)。
### 修改ST工程输入
为了测试Tiling的结果，需要用户根据需求修改input_shapes,修改tiling_func_st.cpp以打印自己期望的结果。
### 生成ST工程输出
完成ST工程的修改后，在sample目录下执行：
```shell
bash build.sh --build_type=gen --target=data
```
对ST工程进行编译和执行，用户可以校验获得的结果是否符合自己的预期。
