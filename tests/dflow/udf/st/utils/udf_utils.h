/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#ifndef UDF_ST_UDF_UTILS_H
#define UDF_ST_UDF_UTILS_H

#include <string>
#include <map>
#include "gtest/gtest.h"
#include "ff_udf_def.pb.h"
#include "ff_deployer.pb.h"
#include "common/data_utils.h"
#include "common/common_define.h"
#include "stub/udf_stub.h"
#include "ascend_hal.h"
#include "flow_func/tensor_data_type.h"
#include "flow_func/ascend_string.h"

namespace FlowFunc {
const std::string &GetUdfModelPath();

void CreateModelDir();

void DeleteModelDir();

std::string CreateBatchModels(int32_t modelNum, const std::string &flowFuncName,
    const std::map<AscendString, ff::udf::AttrValue> &attrMap, bool isBuiltIn = false,
    const std::map<std::string, std::string> &modelAttrs = {},
    int32_t deviceType = Common::kDeviceTypeCpu,
    const std::vector<BufferConfigItem> &bufCfg = {});

std::string CreateModelsWithReleasePkg(int32_t modelNum, const std::string &flowFuncName, const std::string &modelPath);

std::string WriteProto(google::protobuf::MessageLite &protoMsg, const std::string &protoName);

std::string WriteProto(google::protobuf::MessageLite &protoMsg, const std::string &protoName,
    const std::string &protoPath);

void AddModelToBatchModel(ff::deployer::ExecutorRequest_BatchLoadModelMessage &batchLoadModelReq,
    const std::string &modelPath, const std::vector<uint32_t> &inputQueues, const std::vector<uint32_t> &outputQueues,
    const std::map<std::string, std::string> &modelAttrs = {}, int32_t deviceType = Common::kDeviceTypeCpu,
    const bool report_status = false, const bool &catch_exceptions = false,
    const std::vector<uint32_t> statusOutputQueues = {}, const std::vector<uint32_t> logicInputQueues = {});

void CreateUdfModel(ff::udf::UdfModelDef &modelDef, const std::string &flowFuncName, const std::string &ppName,
    const std::map<AscendString, ff::udf::AttrValue> &attrMap, bool isBuiltIn = false,
    const std::map<std::string, std::vector<uint32_t>> &funcInputMaps = {},
    const std::map<std::string, std::vector<uint32_t>> &funcOutputMaps = {},
    const std::vector<BufferConfigItem> &bufCfg = {}, bool stream_input = false);

void SetMbufRetCode(Mbuf *mbuf, int32_t retCode);
void SetMbufTransId(Mbuf *mbuf, uint64_t transId);
void SetMbufDataLabel(Mbuf *mbuf, uint32_t dataLabel);

uint64_t GetMbufTransId(Mbuf *mbuf);

void SetMbufTensorDesc(Mbuf *mbuf, const std::vector<int64_t> &shape, TensorDataType dataType);

void SetMbufHeadMsg(Mbuf *mbuf, const MbufHeadMsg &headMsg);

const MbufHeadMsg *GetMbufHeadMsg(Mbuf *mbuf);

template<typename T>
void DataEnqueue(uint32_t queueId, const std::vector<int64_t> &shape, TensorDataType dataType, T data,
    uint64_t transId = 0, uint32_t dataLabel = 0)
{
    uint32_t dataCount = CalcElementCnt(shape);
    int64_t dataSize = CalcDataSize(shape, dataType);
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(sizeof(RuntimeTensorDesc) + dataSize, 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    SetMbufTensorDesc(mbuf, shape, dataType);
    SetMbufTransId(mbuf, transId);
    SetMbufDataLabel(mbuf, dataLabel);
    void *bufData = nullptr;
    drvRet = halMbufGetBuffAddr(mbuf, &bufData);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    T *rawData = (T *)((uint8_t *)bufData + sizeof(RuntimeTensorDesc));
    for (uint32_t i = 0; i < dataCount; ++i) {
        rawData[i] = data;
    }
    constexpr uint32_t maxWaitSecond = 30;
    uint32_t waitSecond = 0;
    bool needRelease = true;
    while (waitSecond < maxWaitSecond) {
        drvRet = halQueueEnQueue(0, queueId, mbuf);
        if (drvRet == DRV_ERROR_NONE) {
            needRelease = false;
            break;
        } else if (drvRet == DRV_ERROR_QUEUE_FULL) {
            sleep(1);
            waitSecond++;
            continue;
        } else {
            break;
        }
    }
    if (needRelease) {
        halMbufFree(mbuf);
    }
}

template<typename T>
void DataEnqueue(uint32_t queueId, const std::vector<int64_t> &shape, TensorDataType dataType,
    const MbufHeadMsg &headMsg, const T *data)
{
    uint32_t dataCount = CalcElementCnt(shape);
    int64_t dataSize = CalcDataSize(shape, dataType);
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(sizeof(RuntimeTensorDesc) + dataSize, 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    SetMbufHeadMsg(mbuf, headMsg);
    SetMbufTensorDesc(mbuf, shape, dataType);
    void *bufData = nullptr;
    drvRet = halMbufGetBuffAddr(mbuf, &bufData);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    T *rawData = (T *)((uint8_t *)bufData + sizeof(RuntimeTensorDesc));
    for (uint32_t i = 0; i < dataCount; ++i) {
        rawData[i] = data[i];
    }
    constexpr uint32_t maxWaitSecond = 30;
    uint32_t waitSecond = 0;
    bool needRelease = true;
    while (waitSecond < maxWaitSecond) {
        drvRet = halQueueEnQueue(0, queueId, mbuf);
        if (drvRet == DRV_ERROR_NONE) {
            needRelease = false;
            break;
        } else if (drvRet == DRV_ERROR_QUEUE_FULL) {
            sleep(1);
            waitSecond++;
            continue;
        } else {
            break;
        }
    }
    if (needRelease) {
        halMbufFree(mbuf);
    }
}

template<typename T>
void EnqueueControlMsg(uint32_t queueId, const T &controlMsg)
{
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(controlMsg.ByteSizeLong(), 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    void *bufData = nullptr;
    drvRet = halMbufGetBuffAddr(mbuf, &bufData);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    drvRet = halMbufSetDataLen(mbuf, controlMsg.ByteSizeLong());
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    EXPECT_EQ(controlMsg.SerializeToArray(bufData, controlMsg.ByteSizeLong()), true);
    constexpr uint32_t maxWaitSecond = 30;
    uint32_t waitSecond = 0;
    bool needRelease = true;
    drvRet = halQueueEnQueue(0, queueId, mbuf);
    if (drvRet != DRV_ERROR_NONE) {
        halMbufFree(mbuf);
    }
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
}

template<typename T>
void CheckMbufData(Mbuf *mbuf, const std::vector<int64_t> &shape, TensorDataType dataType, T *data, uint32_t data_num)
{
    uint32_t dataCount = CalcElementCnt(shape);
    void *outBufData = nullptr;
    auto drvRet = halMbufGetBuffAddr(mbuf, &outBufData);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    uint64_t outBuffSize = 0;
    drvRet = halMbufGetBuffSize(mbuf, &outBuffSize);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    int64_t expectOutDataSize = CalcDataSize(shape, dataType) + sizeof(RuntimeTensorDesc);
    EXPECT_EQ(outBuffSize, expectOutDataSize);
    RuntimeTensorDesc *tensorDesc = (RuntimeTensorDesc *)outBufData;
    EXPECT_EQ(tensorDesc->shape[0], shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        EXPECT_EQ(tensorDesc->shape[i + 1], shape[i]);
    }
    T *outBufRawData = reinterpret_cast<T *>(static_cast<uint8_t *>(outBufData) + sizeof(RuntimeTensorDesc));
    for (uint32_t i = 0; i < dataCount; ++i) {
        EXPECT_EQ(outBufRawData[i], data[i]);
    }
}

template<typename T>
void CheckMbufData(Mbuf *mbuf, T *data, uint32_t data_num)
{
    void *outBufData = nullptr;
    auto drvRet = halMbufGetBuffAddr(mbuf, &outBufData);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    uint64_t outBuffSize = 0;
    drvRet = halMbufGetBuffSize(mbuf, &outBuffSize);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    const auto headMsg = GetMbufHeadMsg(mbuf);
    int64_t dataOffset = (headMsg->msg_type == static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_DATA))
                         ? sizeof(RuntimeTensorDesc) : 0;
    int64_t expectOutDataSize = sizeof(T) * data_num + dataOffset;
    EXPECT_EQ(outBuffSize, expectOutDataSize);
    RuntimeTensorDesc *tensorDesc = (RuntimeTensorDesc *)outBufData;
    T *outBufRawData = reinterpret_cast<T *>(static_cast<uint8_t *>(outBufData) + dataOffset);
    for (uint32_t i = 0; i < data_num; ++i) {
        EXPECT_EQ(outBufRawData[i], data[i]);
    }
}

template<typename T>
void GetMbufDataAndLen(Mbuf *&mbuf, const T *&data, uint32_t &dataNum)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    data = reinterpret_cast<const T *>(impl->data);
    dataNum = (impl->mbufSize - sizeof(RuntimeTensorDesc)) / sizeof(T);
}
}
#endif // UDF_ST_UDF_UTILS_H
