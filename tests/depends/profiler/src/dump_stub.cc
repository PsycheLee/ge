/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include <fstream>
#include "adx_datadump_server.h"

#include "dump_stub.h"
#include "adump_pub.h"
#include "adump_api.h"
#include "common/checker.h"
#include "common/ge_common/debug/log.h"

#include <iostream>
#include <string>
#include <cstring>
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>

namespace ge {
DumpStub &DumpStub::GetInstance() {
  static DumpStub dump_stub;
  return dump_stub;
}

void DumpStub::AddOpInfo(const Adx::OperatorInfo &info) {
  std::lock_guard<std::mutex> lk(mu_);
  dump_op_infos_.emplace_back(info);
  dump_op_tensors_.emplace_back(std::vector<gert::Tensor>());
  auto &tensors = dump_op_tensors_.back();
  auto &op_info = dump_op_infos_.back();
  tensors.resize(op_info.tensorInfos.size());

  for (size_t i = 0; i < op_info.tensorInfos.size(); ++i) {
    auto &tensor = tensors[i];
    auto tensor_ptr = op_info.tensorInfos[i].tensor;
    tensor.GetShape() = tensor_ptr->GetShape();
    tensor.SetDataType(tensor_ptr->GetDataType());
    tensor.MutableFormat() = tensor_ptr->GetFormat();
    tensor.SetPlacement(tensor_ptr->GetPlacement());
    tensor.MutableTensorData().SetAddr(tensor_ptr->GetAddr(), nullptr);
    tensor.MutableTensorData().SetSize(tensor_ptr->GetSize());
    op_info.tensorInfos[i].tensor = &tensors[i];
  }
}

int32_t DumpStub::SetDump(const char *configPath) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto ret = ge::DumpStub::GetInstance().GetFuncRet("SetDump", 0);
  if (ret != 0) {
    return ret;
  }
  std::ifstream configFile(configPath);
  if (!configFile.is_open()) {
    return -1;
  }
  nlohmann::json configJson;
  try {
    configFile >> configJson;
  } catch (const nlohmann::json::parse_error& e) {
    return -2;
  }
  nlohmann::json dumpConfig = configJson["dump"];
  Adx::DumpType type = Adx::DumpType::OPERATOR;
  if (dumpConfig.find("dump_scene") == dumpConfig.end() &&
    dumpConfig.find("dump_debug") == dumpConfig.end()) {
    type =  Adx::DumpType::OPERATOR;
  } else if (dumpConfig.find("dump_scene") != dumpConfig.end()) {
    std::string dump_scene = dumpConfig["dump_scene"].get<std::string>();
    if (dump_scene == "aic_err_brief_dump") {
      type = Adx::DumpType::ARGS_EXCEPTION;
    } else if (dump_scene == "aic_err_norm_dump") {
      type = Adx::DumpType::EXCEPTION;
    } else if (dump_scene == "aic_err_detail_dump") {
      type = Adx::DumpType::AIC_ERR_DETAIL_DUMP;
    }
  } else {
    type = Adx::DumpType::OP_OVERFLOW;
  }
  dump_configs_[type] = configJson;
  return 0;
}

std::string AdxGetAdditionalInfo(const Adx::OperatorInfo &info, const std::string key) {
  const auto &iter = info.additionalInfo.find(key);
  if (iter != info.additionalInfo.end()) {
    return iter->second;
  }
  return "";
}

std::string AdxGetTilingKey(const Adx::OperatorInfo &info) {
  return AdxGetAdditionalInfo(info, Adx::DUMP_ADDITIONAL_TILING_KEY);
}

bool AdxGetArgsInfo(const Adx::OperatorInfo &info, void *&addr, uint64_t &length) {
  if (info.deviceInfos.size() == 0) {
    return false;
  }

  for (const auto &device_info : info.deviceInfos) {
    if (device_info.name == Adx::DEVICE_INFO_NAME_ARGS) {
      addr = device_info.addr;
      length = device_info.length;
      return true;
    }
  }
  return false;
}

bool AdxGetWorkspaceInfo(const Adx::OperatorInfo &info, uint32_t index, void *&addr, uint64_t &length) {
  uint32_t i = 0;
  for (const auto &tensorInfo : info.tensorInfos) {
    if (tensorInfo.type == Adx::TensorType::WORKSPACE) {
      if (i == index) {
        addr = tensorInfo.tensor->GetAddr();
        length = tensorInfo.tensor->GetSize();
        return true;
      }
      ++i;
    }
  }
  return false;
}
}  // namespace ge

int AdxDataDumpServerUnInit() {
  return 0;
}

int AdxDataDumpServerInit() {
  return 0;
}

namespace Adx {

int32_t AdumpSetDump(const char *configPath) {
  return ge::DumpStub::GetInstance().SetDump(configPath);
}

void AdumpPrintWorkSpace(const void *work_addr, const size_t work_size, rtStream_t stream, const char *opType) {
  (void)work_addr;
  (void)work_size;
  (void)stream;
  (void)opType;
  return;
}

void *AdumpGetDFXInfoAddrForStatic(uint32_t space, uint64_t &atomicIndex) {
  (void)space;
  return ge::DumpStub::GetInstance().GetStatic(space, atomicIndex);
}

void *AdumpGetDFXInfoAddrForDynamic(uint32_t space, uint64_t &atomicIndex) {
  (void)space;
  return ge::DumpStub::GetInstance().GetDynamic(space, atomicIndex);
}

uint64_t AdumpGetDumpSwitch(const Adx::DumpType dumpType) {
  (void)dumpType;
  return ge::DumpStub::GetInstance().GetEnableFlag();
}

int32_t AdumpUnSetDump() {
  return 0;
}

int32_t AdumpAddExceptionOperatorInfo(const OperatorInfo &opInfo) {
  ge::DumpStub::GetInstance().AddOpInfo(opInfo);
  return ge::DumpStub::GetInstance().GetFuncRet("AdumpAddExceptionOperatorInfo", 0);
}

int32_t AdumpDelExceptionOperatorInfo(uint32_t deviceId, uint32_t streamId) {
  bool is_found = ge::DumpStub::GetInstance().DelOpInfo(deviceId, streamId);
  return is_found ? ge::DumpStub::GetInstance().GetFuncRet("AdumpDelExceptionOperatorInfo", 0) : -1;
}
}  // namespace Adx
