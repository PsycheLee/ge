/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "udf_utils.h"
#include <fstream>
#include "mmpa/mmpa_api.h"
#include "stub/udf_stub.h"

namespace FlowFunc {
namespace {
const std::string g_udfModelPath = "./udf_models" + std::to_string(getpid()) + "/";
}

const std::string &GetUdfModelPath()
{
    return g_udfModelPath;
}

void CreateModelDir()
{
    mmMkdir(g_udfModelPath.c_str(), 0700);
}

void DeleteModelDir()
{
    mmRmdir(g_udfModelPath.c_str());
}

std::string CreateBatchModels(int32_t modelNum, const std::string &flowFuncName,
    const std::map<AscendString, ff::udf::AttrValue> &attrMap, bool isBuiltIn,
    const std::map<std::string, std::string> &modelAttrs, int32_t deviceType,
    const std::vector<BufferConfigItem> &bufCfg)
{
    uint32_t queueIdx = 0;
    ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
    for (int32_t i = 0; i < modelNum; ++i) {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, flowFuncName, flowFuncName, attrMap, isBuiltIn, {}, {}, bufCfg);
        std::string modelFileName(flowFuncName + "_" + std::to_string(i) + ".proto");
        auto protoPath = WriteProto(modelDef, modelFileName);
        uint32_t inputQid = queueIdx++;
        uint32_t outputQid = queueIdx++;
        AddModelToBatchModel(batchLoadModelReq, protoPath, {inputQid}, {outputQid}, modelAttrs, deviceType);
    }
    return WriteProto(batchLoadModelReq, "batch_model.proto");
}

void CreateUdfModelWithReleasePkg(
    ff::udf::UdfModelDef &modelDef, const std::string &flowFuncName)
{
    auto udfDef = modelDef.add_udf_def();
    udfDef->set_name(flowFuncName);
    udfDef->set_func_name(flowFuncName);
    udfDef->set_bin_name("libudf.so");
}

std::string CreateModelsWithReleasePkg(int32_t modelNum, const std::string &flowFuncName, const std::string &modelPath)
{
    uint32_t queueIdx = 0;
    ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
    for (int32_t i = 0; i < modelNum; ++i) {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModelWithReleasePkg(modelDef, flowFuncName);
        std::string modelFileName(flowFuncName + "_" + std::to_string(i) + ".proto");
        auto protoPath = WriteProto(modelDef, modelFileName, modelPath);
        uint32_t inputQid = queueIdx++;
        uint32_t outputQid = queueIdx++;
        // std::map<std::string, std::string> attrs;
        AddModelToBatchModel(batchLoadModelReq, protoPath, {inputQid}, {outputQid}, {});
    }
    return WriteProto(batchLoadModelReq, "batch_model.proto", modelPath);
}

void AddModelToBatchModel(ff::deployer::ExecutorRequest_BatchLoadModelMessage &batchLoadModelReq,
    const std::string &modelPath, const std::vector<uint32_t> &inputQueues, const std::vector<uint32_t> &outputQueues,
    const std::map<std::string, std::string> &modelAttrs, int32_t deviceType,
    const bool report_status, const bool &catch_exceptions,
    const std::vector<uint32_t> statusOutputQueues, const std::vector<uint32_t> logicInputQueues)
{
    auto model = batchLoadModelReq.add_models();
    model->set_model_path(modelPath);
    auto queueAttrs = model->mutable_model_queues_attrs();
    int32_t index = 0;
    for (auto qid:inputQueues) {
        auto inputQueue = queueAttrs->add_input_queues_attrs();
        inputQueue->set_queue_id(qid);
        inputQueue->set_device_type(deviceType);
        inputQueue->set_device_id(0);
        if (report_status) {
            inputQueue->set_global_logic_id(logicInputQueues[index]);
            index++;
        }
    }
    for (auto qid:outputQueues) {
        auto outputQueue = queueAttrs->add_output_queues_attrs();
        outputQueue->set_queue_id(qid);
        outputQueue->set_device_type(deviceType);
        outputQueue->set_device_id(0);
    }
    if (report_status || catch_exceptions) {
        model->set_is_dynamic_sched(true);
        model->set_need_report_status(report_status);
        model->set_enable_exception_catch(catch_exceptions);
        auto statusQueues = model->mutable_status_queues();
        for (const auto &statusOutputQueue : statusOutputQueues) {
            auto statusOutputQueueAttrs = statusQueues->add_output_queues_attrs();
            statusOutputQueueAttrs->set_queue_id(statusOutputQueue);
            statusOutputQueueAttrs->set_device_type(deviceType);
            statusOutputQueueAttrs->set_device_id(0);
        }
    }
    auto attrs = model->mutable_attrs();
    for (const auto &attr : modelAttrs) {
        (*attrs)[attr.first] = attr.second;
    }
}
std::string WriteProto(google::protobuf::MessageLite &protoMsg, const std::string &protoName,
    const std::string &protoPath)
{
    std::ofstream outStream;
    std::string path(protoPath);
    if (!protoPath.empty() && protoPath.at(protoPath.length() -1) != '/') {
        path.append("/");
    }
    path.append(protoName);
    outStream.open(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
    protoMsg.SerializeToOstream(&outStream);
    outStream.close();
    return path;
}
std::string WriteProto(google::protobuf::MessageLite &protoMsg, const std::string &protoName)
{
    return WriteProto(protoMsg, protoName, g_udfModelPath);
}

void CreateUdfModel(ff::udf::UdfModelDef &modelDef, const std::string &flowFuncName, const std::string &ppName,
    const std::map<AscendString, ff::udf::AttrValue> &attrMap, bool isBuiltIn,
    const std::map<std::string, std::vector<uint32_t>> &funcInputMaps,
    const std::map<std::string, std::vector<uint32_t>> &funcOutputMaps,
    const std::vector<BufferConfigItem> &bufCfg, bool stream_input)
{
    auto udfDef = modelDef.add_udf_def();
    udfDef->set_name(ppName);
    if (isBuiltIn) {
        udfDef->set_bin_name("libbuilt_in_flowfunc.so");
    } else {
        udfDef->set_bin_name(flowFuncName + ".so");
    }
    udfDef->set_func_name(flowFuncName);
    if (stream_input) {
        udfDef->add_stream_input_func_name(flowFuncName);
    }
    auto protoAttrs = udfDef->mutable_attrs();
    for (auto &attr : attrMap) {
        protoAttrs->insert({attr.first.GetString(), attr.second});
    }

    if (!funcInputMaps.empty()) {
        for (auto &map : funcInputMaps) {
            auto inputMap = udfDef->mutable_func_inputs_map();
            auto &inputs = (*inputMap)[map.first];
            for (auto index : map.second) {
                inputs.add_num(index);
            }
        }
    }
    if (!funcOutputMaps.empty()) {
        for (auto &map : funcOutputMaps) {
            auto outputMap = udfDef->mutable_func_outputs_map();
            for (auto index : map.second) {
                (*outputMap)[map.first].add_num(index);
            }
        }
    }
    for (auto &cfg : bufCfg) {
        auto cfgProto = udfDef->add_user_buf_cfg();
        cfgProto->set_total_size(cfg.total_size);
        cfgProto->set_blk_size(cfg.blk_size);
        cfgProto->set_max_buf_size(cfg.max_buf_size);
        cfgProto->set_page_type(cfg.page_type);
    }
}

void SetMbufRetCode(Mbuf *mbuf, int32_t ret_code)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    impl->headMsg.ret_code = ret_code;
}

void SetMbufTransId(Mbuf *mbuf, uint64_t trans_id)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    impl->headMsg.trans_id = trans_id;
}

void SetMbufDataLabel(Mbuf *mbuf, uint32_t data_label)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    impl->headMsg.data_label = data_label;
}

uint64_t GetMbufTransId(Mbuf *mbuf)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    return impl->headMsg.trans_id;
}

void SetMbufTensorDesc(Mbuf *mbuf, const std::vector<int64_t> &shape, TensorDataType dataType)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    impl->tensorDesc.dtype = (int64_t)dataType;
    impl->tensorDesc.shape[0] = shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        impl->tensorDesc.shape[i + 1] = shape[i];
    }
}

void SetMbufHeadMsg(Mbuf *mbuf, const MbufHeadMsg &headMsg)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    impl->headMsg = headMsg;
}

const MbufHeadMsg *GetMbufHeadMsg(Mbuf *mbuf)
{
    MbufStImpl *impl = (MbufStImpl *)mbuf;
    return &impl->headMsg;
}
}
