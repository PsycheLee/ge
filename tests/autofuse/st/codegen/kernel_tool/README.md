一、工具用途
该工具主要用于定位kernel存在的UB非对齐访问类问题

二、工具文件列表
├── autofuse_tiling_data.h
├── kernel.cpp
├── main.cpp
├── Makefile
└── tiling.cpp
文件对应关系如下：
autofuse_tiling_data.h <-------> kernel_meta_xxxxxxx/te_ascbackend_xxxx/device/autofuse_tiling_data.h
kernel.cpp <-------> kernel_meta_xxxxxxx/te_ascbackend_xxxx/device/autofuse_xxx_op_kernel.cpp
tiling.cpp <-------> kernel_meta_xxxxxxx/te_ascbackend_xxxx/host/autofuse_xxx_tiling_func.cpp
编译工具前把对应的文件替换覆盖即可

三、编写测试用例
main.cpp是测试用例入口
需要声明一下该文件调用的的tiling函数AutofuseTiling和kernel函数
然后按照kernel函数的输入输出要求构造输入输出，通过ICPU_RUN_KF调用对应的kernel函数即可。

四、编译工具
make CANN_INSTALL_PATH=/usr/local/Ascend/latest

注：
1.编译的时候需要指定CANN包的安装路径
make CANN_INSTALL_PATH=/usr/local/Ascend/latest
2.autofuse_xxx_tiling_func.cpp编译过程中会有报错：
1).需要把AutofuseTiling函数定义提到#ifndef __CCE_KT_TEST__宏外边
2).AutofuseTiling函数内调用的ge::GRAPH_FAILED和ge::GRAPH_SUCCESS用-1和0替换就可以
3).如下几个宏改成如下形式，或直接定义为空
#define OP_LOGD(OP_NAME, info, ...) printf("[" OP_NAME "][DEBUG]" info "\n", ##VA_ARGS)
#define OP_LOGI(OP_NAME, info, ...) printf("[" OP_NAME "][INFO]" info "\n", ##VA_ARGS)
#define OP_LOGW(OP_NAME, info, ...) printf("[" OP_NAME "][WARNING]" info "\n", ##VA_ARGS)
#define OP_LOGE(OP_NAME, info, ...) printf("[" OP_NAME "][ERROR]" info "\n", ##VA_ARGS)
#define OP_EVENT(OP_NAME, info, ...) printf("[" OP_NAME "][EVENT]" info "\n", ##VA_ARGS)
3.autofuse_xxx_op_kernel.cpp文件头加如下两行代码
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;

五、执行工具
./test_kernel

注：
app执行如果报找不到so，可以source一下环境变量：
source /usr/local/Ascend/latest/bin/setenv.bash