# RFC-004: OM2 支持 ACL 加载

## 摘要
本提案旨在对新增的 OM2 格式做 ACL 接口适配，支持 OM2 格式模型的加载与执行。

## 动机

### 背景
AscendCL（Ascend Computing Language）是一套用于在昇腾平台上开发深度神经网络应用的C语言API库，提供运行资源管理、内存管理、模型加载与执行、算子加载与执行、媒体数据处理等API，能够实现利用昇腾硬件计算资源、在昇腾CANN平台上进行深度学习推理计算、图形图像预处理、单算子加速计算等能力。简单来说，就是统一的API框架，实现对所有资源的调用。

当前 ACL 接口支持 OM 格式的加载与执行。OM2 格式的新增，需要 ACL 接口适配以实现新格式的加载。

### 目标
1. ACL 接口适配：在不影响 OM 格式加载的前提下，实现 ACL 接口支持 OM2 格式加载与执行模型。
2. om2 executor资源管理：管控executor资源的创建、执行和销毁。

## 整体设计

不改变 ACL 接口的现有使用方式，接口内部实现同时支持 OM、OM2 模型打包格式的支持。ACL 接口内部识别 OM2 场景，通过分支代码将 OM 与 OM2 的执行流程分隔开。

## 详细设计

在离线场景下，调用 aclmdlLoad 系列接口加载 OM2 模型，调用 aclmdlExecute 系列接口执行推理。ACL 接口内部区分 OM2 和 OM，从用户视角看，OM2 接口原型与调用流程均与 OM 模型一致。

- 如何区分 OM2 和 OM 模型

  OM2 是 ZIP 文件，首部字符固定为[0x504B0304];OM 文件是私有格式，首部字符固定为[0x494D4F44]。可通过首部字符来区分模型文件。

- 如何管理模型 model_id

  GE成功加载模型后返回 model_id 作为后续识别模型的标志。

- 模型管理与执行

  OM2ModelExecutor 用于支持 OM2 模型的加载与执行。加载模型时由 ACL 创建和缓存该执行器，执行时通过 model_id 获取对应的执行器并调用执行接口。


### om2 executor 管理

ACL 资源管理器新增适配，支持 om2 executor 的新增与删除。

## 实现计划

### 阶段一：ACL 接口支持部分静态 Shape 模型转换为 OM2（2026/02/01~2026/03/30）
该阶段适配的接口：

|接口名| 功能支持情况 |交付时间|
|-|-|-|
|aclmdlLoadFromFile|支持|330|
|aclmdlLoadWithConfig|部分支持|330|
|aclmdlUnLoad|支持|330|
|aclmdlExecute|支持|330|
|aclmdlExecuteAsync|支持|330|
|aclmdlExecuteV2|支持|330|
|aclmdlGetDesc|支持|330|
|aclmdlSetConfigOpt|支持|330|
|aclmdlSetExecConfigOpt|支持|330|
|aclmdlDestroyExecConfigHandle|支持|330|

aclmdlLoadWithConfig 支持情况：
|配置项|是否支持|
|-|-|
|ACL_MDL_PRIORITY_INT32|支持|  
|ACL_MDL_LOAD_TYPE_SIZET|仅支持ACL_MDL_LOAD_FROM_FILE|  
|ACL_MDL_PATH_PTR|支持|  
|ACL_MDL_MEM_ADDR_PTR|不支持|  
|ACL_MDL_MEM_SIZET|不支持|  
|ACL_MDL_WEIGHT_ADDR_PTR|不支持|  
|ACL_MDL_WEIGHT_SIZET|不支持|  
|ACL_MDL_WORKSPACE_ADDR_PTR|不支持|  
|ACL_MDL_WORKSPACE_SIZET|不支持|  
|ACL_MDL_INPUTQ_NUM_SIZET|不支持|  
|ACL_MDL_INPUTQ_ADDR_PTR|不支持|  
|ACL_MDL_OUTPUTQ_NUM_SIZET|不支持|  
|ACL_MDL_OUTPUTQ_ADDR_PTR|不支持|  
|ACL_MDL_WORKSPACE_MEM_OPTIMIZE|不支持|
|ACL_MDL_WEIGHT_PATH_PTR|不支持|
|ACL_MDL_MODEL_DESC_PTR|不支持|
|ACL_MDL_MODEL_DESC_SIZET|不支持|
|ACL_MDL_KERNEL_PTR|不支持|
|ACL_MDL_KERNEL_SIZET|不支持|
|ACL_MDL_KERNEL_ARGS_PTR|不支持|
|ACL_MDL_KERNEL_ARGS_SIZET|不支持|
|ACL_MDL_STATIC_TASK_PTR|不支持|
|ACL_MDL_STATIC_TASK_SIZET|不支持|
|ACL_MDL_DYNAMIC_TASK_PTR|不支持|
|ACL_MDL_DYNAMIC_TASK_SIZET|不支持|
|ACL_MDL_MEM_MALLOC_POLICY_SIZET|不支持|
|ACL_MDL_FIFO_PTR|不支持|
|ACL_MDL_FIFO_SIZET|不支持|

aclmdlExecuteV2 支持情况：
|配置项|是否支持|
|-|-|
|ACL_MDL_STREAM_SYNC_TIMEOUT|支持|
|ACL_MDL_EVENT_SYNC_TIMEOUT|支持|
|ACL_MDL_WORK_ADDR_PTR|不支持|
|ACL_MDL_WORK_SIZET|不支持|
|ACL_MDL_MPAIMID_SIZET|系统预留|
|ACL_MDL_AICQOS_SIZET|系统预留|
|ACL_MDL_AICOST_SIZET|系统预留|
|ACL_MDL_MEC_TIMETHR_SIZET|系统预留|

### 阶段二：ACL 接口完整支持静态 Shape 模型转换为 OM2（2026/03/30~2026/06/30）
该阶段适配的接口如下：

|接口名|功能支持情况|交付时间|
|-|-|-|
|aclmdlQuerySize|支持|630|
|aclmdlLoadFromFileWithMem|支持|630|
|aclmdlQuerySizeFromMem|支持|630|
|aclmdlGetDescFromMem|支持|630|

## ACL接口适配分析表

|接口名|接口分类|接口概述|OM2是否需要适配|
|-|-|-|-|
|aclmdlLoadFromFile|Load/Unload|加载离线模型|是|
|aclmdlLoadFromFileWithMem|Load/Unload|加载离线模型，用力自行管理模型运行的内存|是|
|aclmdlSetConfigOpt|Load/Unload|设置模型加载的配置项|否|
|aclmdlLoadWithConfig|Load/Unload|指定配置信息并加载模型|是|
|aclmdlUnLoad|Load/Unload|卸载模型|是|
|aclmdlExecute|Execute|执行模型推理|是|
|aclmdlExecuteAsync|Execute|异步执行模型推理|是|
|aclmdlSetExecConfigOpt|Execute|设置模型执行的配置项|否|
|aclmdlExecuteV2|Execute|根据aclmdlSetExecConfigOpt的配置执行模型推理|是|
|aclmdlQuerySize|Execute|根据模型文件获取执行时所需的权值内存大小、工作内存大小|是|
|aclmdlDestroyExecConfigHandle|aclmdlExecConfigHandle|销毁aclmdlExecConfigHandle|否|
|aclmdlGetDesc|aclmdlDesc|根据模型ID获取模型描述信息|是|
|aclmdlQuerySizeFromMem|Execute|根据内存中的模型数据获取执行时所需的权值内存大小、工作内存大小|是|
|aclmdlGetDescFromMem|aclmdlDesc|从内存中获取模型描述信息|是|
|aclmdlCreateDesc|aclmdlDesc|创建aclmdlDesc模型描述信息|否|
|aclmdlDestroyDesc|aclmdlDesc|销毁aclmdlDesc|否|
|aclmdlGetNumInputs|aclmdlDesc|根据模型描述信息获取模型的输入个数|否|
|aclmdlGetNumOutputs|aclmdlDesc|根据模型描述信息获取模型的输出个数|否|
|aclmdlGetInputSizeByIndex|aclmdlDesc|根据模型描述信息获取指定输入的大小|否|
|aclmdlGetOutputSizeByIndex|aclmdlDesc|根据模型描述信息获取指定输出的大小|否|
|aclmdlGetInputNameByIndex|aclmdlDesc|根据模型描述信息获取指定输入的输入名称|否|
|aclmdlGetOutputNameByIndex|aclmdlDesc|根据模型描述信息获取指定输出的输出算子名称、算子输出边的下标、top名称或输出名称|否|

## acl接口调用示例
样例选取自《AscendCL应用开发(C&C++)》**快速入门**章节

```
#include "acl/acl.h"
#include <iostream>
#include <fstream>
#include <cstring>
#include <map>
#include <math.h>

using namespace std;
int32_t deviceId = 0;
uint32_t modelId;
size_t pictureDataSize = 0;
void *pictureHostData;
void *pictureDeviceData;
aclmdlDataset *inputDataSet;
aclDataBuffer *inputDataBuffer;
aclmdlDataset *outputDataSet;
aclDataBuffer *outputDataBuffer;
aclmdlDesc *modelDesc;
size_t outputDataSize = 0;
void *outputDeviceData;
void *outputHostData;

void InitResource()
{
	aclError ret = aclInit(nullptr);
	ret = aclrtSetDevice(deviceId);
}

void LoadModel(const char* modelPath)
{
	aclError ret = aclmdlLoadFromFile(modelPath, &modelId);
}

//申请内存，使用C/C++标准库的函数将测试图片读入内存
void ReadPictureTotHost(const char *picturePath)
{
	string fileName = picturePath;
	ifstream binFile(fileName, ifstream::binary);
	binFile.seekg(0, binFile.end);
	pictureDataSize = binFile.tellg();
	binFile.seekg(0, binFile.beg);
	aclError ret = aclrtMallocHost(&pictureHostData, pictureDataSize);
	binFile.read((char*)pictureHostData, pictureDataSize);
	binFile.close();
}

//申请Device侧的内存，再以内存复制的方式将内存中的图片数据传输到Device
void CopyDataFromHostToDevice()
{
	aclError ret = aclrtMalloc(&pictureDeviceData, pictureDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
	ret = aclrtMemcpy(pictureDeviceData, pictureDataSize, pictureHostData, pictureDataSize, ACL_MEMCPY_HOST_TO_DEVICE);
}

void LoadPicture(const char* picturePath)
{
	ReadPictureTotHost(picturePath);
	CopyDataFromHostToDevice();
}

// 准备模型推理的输入数据结构
void CreateModelInput()
{
    // 创建aclmdlDataset类型的数据，描述模型推理的输入
	inputDataSet = aclmdlCreateDataset();
	inputDataBuffer = aclCreateDataBuffer(pictureDeviceData, pictureDataSize);
	aclError ret = aclmdlAddDatasetBuffer(inputDataSet, inputDataBuffer);
}

// 准备模型推理的输出数据结构
void CreateModelOutput()
{
    // 创建模型描述信息
	modelDesc =  aclmdlCreateDesc();
	aclError ret = aclmdlGetDesc(modelDesc, modelId);
    // 创建aclmdlDataset类型的数据，描述模型推理的输出
	outputDataSet = aclmdlCreateDataset();
    // 获取模型输出数据需占用的内存大小，单位为Byte
	outputDataSize = aclmdlGetOutputSizeByIndex(modelDesc, 0);
    // 申请输出内存
	ret = aclrtMalloc(&outputDeviceData, outputDataSize, ACL_MEM_MALLOC_HUGE_FIRST);
	outputDataBuffer = aclCreateDataBuffer(outputDeviceData, outputDataSize);
	ret = aclmdlAddDatasetBuffer(outputDataSet, outputDataBuffer);
}

// 执行模型
void Inference()
{
    CreateModelInput();
	CreateModelOutput();
	aclError ret = aclmdlExecute(modelId, inputDataSet, outputDataSet);
}

void PrintResult()
{
        // 获取推理结果数据
        aclError ret = aclrtMallocHost(&outputHostData, outputDataSize);
        ret = aclrtMemcpy(outputHostData, outputDataSize, outputDeviceData, outputDataSize, ACL_MEMCPY_DEVICE_TO_HOST);
        // 将内存中的数据转换为float类型
        float* outFloatData = reinterpret_cast<float *>(outputHostData);

        // 屏显测试图片的top5置信度的类别编号
        map<float, unsigned int, greater<float>> resultMap;
        for (unsigned int j = 0; j < outputDataSize / sizeof(float);++j)
        {
                resultMap[*outFloatData] = j;
                outFloatData++;
        }

        // do data processing with softmax and print top 5 classes
        double totalValue=0.0;
        for (auto it = resultMap.begin(); it != resultMap.end(); ++it) {
            totalValue += exp(it->first);
        }

        int cnt = 0;
        for (auto it = resultMap.begin();it != resultMap.end();++it)
        {
                if(++cnt > 5)
                {
                        break;
                }
                printf("top %d: index[%d] value[%lf] \n", cnt, it->second, exp(it->first) /totalValue);
        }
}

void UnloadModel()
{
    // 释放模型描述信息
	aclmdlDestroyDesc(modelDesc);
    // 卸载模型
	aclmdlUnload(modelId);
}

void UnloadPicture()
{
	aclError ret = aclrtFreeHost(pictureHostData);
	pictureHostData = nullptr;
	ret = aclrtFree(pictureDeviceData);
	pictureDeviceData = nullptr;
	aclDestroyDataBuffer(inputDataBuffer);
	inputDataBuffer = nullptr;
	aclmdlDestroyDataset(inputDataSet);
	inputDataSet = nullptr;
	
	ret = aclrtFreeHost(outputHostData);
	outputHostData = nullptr;
	ret = aclrtFree(outputDeviceData);
	outputDeviceData = nullptr;
	aclDestroyDataBuffer(outputDataBuffer);
	outputDataBuffer = nullptr;
	aclmdlDestroyDataset(outputDataSet);
	outputDataSet = nullptr;
}

void DestroyResource()
{
	aclError ret = aclrtResetDevice(deviceId);
	aclFinalize();
}

int main()
{	
    // 1.定义一个资源初始化的函数，用于AscendCL初始化、运行管理资源申请（指定计算设备）
	InitResource();
	
    // 2.定义一个模型加载的函数，加载图片分类的模型，后续推理使用，若om文件不在model目录下，请根据实际存放目录修改此处的代码
	const char *modelPath = "../model/resnet50.om2";
	LoadModel(modelPath);
	
    // 3.定义一个读图片数据的函数，将测试图片数据读入内存，并传输到Device侧，后续推理使用
    const char *picturePath = "../data/dog1_1024_683.bin";
	LoadPicture(picturePath);
	
    // 4.定义一个推理的函数，用于执行推理
	Inference();
	
    // 5.定义一个推理结果数据处理的函数，用于在终端上屏显测试图片的top5置信度的类别编号
	PrintResult();
	
    // 6.定义一个模型卸载的函数，卸载图片分类的模型
	UnloadModel();
	
    // 7.定义一个函数，用于释放内存、销毁推理相关的数据类型，防止内存泄露
	UnloadPicture();
	
    // 8.定义一个资源去初始化的函数，用于AscendCL去初始化、运行管理资源释放（释放计算设备）
	DestroyResource();
}

```