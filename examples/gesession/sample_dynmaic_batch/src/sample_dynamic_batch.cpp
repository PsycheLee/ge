/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge/ge_api_v2.h"
#include "acl/acl_rt.h"
#include "parser/onnx_parser.h"
#include <vector>
#include <map>
#include <fstream>
#include <numeric>


#define INFO_LOG(fmt, ...)  fprintf(stdout, "[INFO]  " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)

enum Result {
    SUCCESS = 0,
    FAILED = 1
};

// read bin file to the allocated memory
Result ReadBinFile(const std::string &fileName, char *inputData, uint32_t &picDataSize)
{
    std::ifstream binFile(fileName);
    if (!binFile.is_open()) {
        ERROR_LOG("file:%s open failed", fileName.c_str());
        return FAILED;
    }
    binFile.seekg(0, std::ifstream::end);
    picDataSize = binFile.tellg();
    if (picDataSize == 0U) {
        ERROR_LOG("file:%s is empty", fileName.c_str());
        binFile.close();
        return FAILED;
    }
    binFile.seekg(0, std::ifstream::beg);
    binFile.read(inputData, picDataSize);
    binFile.close();
    return SUCCESS;
}

Result LoadDataFromFile(const std::vector<std::string> &binFiles, const std::initializer_list<int64_t> &dims,
                        std::vector<gert::Tensor> &inputs)
{
    const std::vector<int64_t> inputDims(dims);
    if (binFiles.empty() || inputDims.empty()) {
        ERROR_LOG("Please check input bin file num and input dims");
        return FAILED;
    }

    if (binFiles.size() < inputDims[0]) {
        ERROR_LOG("input bin file less than batchSize");
        return FAILED;
    }

    int64_t shapeSize = std::accumulate(inputDims.begin(), inputDims.end(), 1LL, std::multiplies<>());
    const int32_t dataTypeSize = ge::GetSizeByDataType(ge::DT_FLOAT);
    void *inputData = nullptr;
    int64_t inputDataSize = 0;
    aclError aclRet = aclrtMallocHost(&inputData, shapeSize * dataTypeSize * inputDims[0]);
    if (aclRet != ACL_SUCCESS) {
        ERROR_LOG("Malloc host memory failed.");
        return FAILED;
    }

    for (size_t idx = 0; idx < inputDims[0]; idx++) {
        INFO_LOG("start to process file:%s", binFiles[idx].c_str());
        uint32_t picDataSize = 0;
        if (ReadBinFile(binFiles[idx], static_cast<char *>(inputData) + inputDataSize, picDataSize) != SUCCESS) {
            ERROR_LOG("load file:%s failed", binFiles[idx].c_str());
            aclrtFreeHost(inputData);
            return FAILED;
        }
        inputDataSize += picDataSize;
    }

    const gert::StorageShape tensor_shape(dims, dims);
    const gert::StorageFormat tensor_format(ge::FORMAT_ND, ge::FORMAT_ND, {});
    gert::Tensor tensor(tensor_shape, tensor_format, gert::kOnHost, ge::DT_FLOAT, inputData, nullptr);
    inputs.push_back(std::move(tensor));

    return SUCCESS;
}

void ProcessOutputResult(std::vector<gert::Tensor> &outputs)
{
    for (size_t idx = 0; idx < outputs.size(); idx++) {
        float *outputData = outputs[idx].GetData<float>();
        const int64_t outputShapeSize = outputs[idx].GetShapeSize();
        // resnet50 model output shape is [batchSize, 1000]
        const int64_t dim1 = outputs[idx].GetStorageShape().GetDim(1U); // the expected dim1 is 1000
        for (size_t i = 0; i < outputShapeSize / dim1; i++) {
            INFO_LOG("Result of picture %zu:", i + 1U);
            std::map<float, uint32_t, std::greater<>> resultMap;
            for (uint32_t j = 0; j < dim1; j++) {
                resultMap[*outputData] = j;
                outputData++;
            }

            int cnt = 0;
            for (auto it = resultMap.begin(); it != resultMap.end(); ++it) {
                // Print top 5
                if (++cnt > 5) {
                    break;
                }

                INFO_LOG("top %d: index[%u] value[%lf]", cnt, it->second, it->first);
            }
        }
    }

    INFO_LOG("output data success");
}


int main()
{
    INFO_LOG("SAMPLE start to execute.");

    const std::map<ge::AscendString, ge::AscendString> options{
        {"ge.graphRunMode", "0"}
    };
    ge::Status ret = ge::GEInitializeV2(options);
    if (ret != ge::SUCCESS) {
        ERROR_LOG("Initialize ge failed.");
        return FAILED;
    }
    INFO_LOG("ge initialize success");

    constexpr int32_t deviceId = 0U;
    aclError aclRet = aclrtSetDevice(deviceId);
    if (aclRet != ACL_SUCCESS) {
        ERROR_LOG("Set device failed, device id:%d", deviceId);
        ge::GEFinalizeV2();
        return FAILED;
    }
    INFO_LOG("set device %d success", deviceId);

    // parse onnx model and build ge graph
    ge::Graph graph("resnet50_dynamic_batch");
    const std::string modelPath = "../model/resnet50_Opset16.onnx";
    // resnet50_Opset16.onnx is static model, input node is x:[1, 3, 224, 224]
    const ge::graphStatus graphRet = ge::aclgrphParseONNX(modelPath.c_str(), {}, graph);
    if (graphRet != ge::GRAPH_SUCCESS) {
        ERROR_LOG("Parse onnx model failed, model:%s", modelPath.c_str());
        ge::GEFinalizeV2();
        return FAILED;
    }
    INFO_LOG("parse model %s success", modelPath.c_str());

    // create GeSession
    ge::GeSession session({});

    constexpr uint32_t graphId = 0U;
    const std::map<ge::AscendString, ge::AscendString> graph_options{
        {"ge.inputShape", "x:-1,3,224,224"},
        {"ge.dynamicDims", "1;2;4;8"},
        {"ge.dynamicNodeType", "1"}
    };
    // enable dynamic batch
    ret = session.AddGraph(graphId, graph, graph_options);
    if (ret != ge::SUCCESS) {
        ERROR_LOG("[GeSession] add graph failed, graph id:%d", graphId);
        ge::GEFinalizeV2();
        return FAILED;
    }
    INFO_LOG("graph add success");

    std::vector<ge::Tensor> input_tensors;
    const std::initializer_list<int64_t> dims{2, 3, 224, 224};
    const ge::Shape input_shape(dims); // batchSize:2
    // set specific input tensor
    const ge::Tensor input_tensor(ge::TensorDesc(input_shape, ge::FORMAT_NCHW, ge::DT_FLOAT));
    input_tensors.push_back(input_tensor);

    ret = session.CompileGraph(graphId, input_tensors);
    if (ret != ge::SUCCESS) {
        ERROR_LOG("[GeSession] compile graph failed, graph id:%d", graphId);
        ge::GEFinalizeV2();
        return FAILED;
    }
    INFO_LOG("graph compile success");

    std::vector<gert::Tensor> inputs;
    std::vector<gert::Tensor> outputs;
    std::vector<std::string> testFiles = {"../data/dog1_1024_683.bin","../data/dog2_1024_683.bin"};

    if (LoadDataFromFile(testFiles, dims, inputs) != SUCCESS) {
        ERROR_LOG("LoadDataFromFile failed.");
        ge::GEFinalizeV2();
        return FAILED;
    }

    ret = session.RunGraph(graphId, inputs, outputs);
    if (ret != ge::SUCCESS) {
        ERROR_LOG("[GeSession] run graph failed, graph id:%d", graphId);
        ge::GEFinalizeV2();
        return FAILED;
    }
    INFO_LOG("graph run success");

    // print output result
    ProcessOutputResult(outputs);

    for (auto& tensor : inputs) {
        aclRet = aclrtFreeHost(tensor.GetAddr());
        if (aclRet != ACL_SUCCESS) {
            ERROR_LOG("free host memory failed");
            ge::GEFinalizeV2();
            return FAILED;
        }
    }

    aclRet = aclrtResetDevice(deviceId);
    if (aclRet != ACL_SUCCESS) {
        ERROR_LOG("Reset device failed, device id:%d", deviceId);
        ge::GEFinalizeV2();
        return FAILED;
    }

    ret = ge::GEFinalizeV2();
    if (ret != ge::SUCCESS) {
        ERROR_LOG("Finalize ge failed.");
        return FAILED;
    }

    INFO_LOG("SAMPLE PASSED.");
    return SUCCESS;
}
